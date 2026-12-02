// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Runs Depth Pro 2 Small in a `dp2 infer` child on ONNX Runtime's CPU
//! provider, and compares the depth with the values that `dp2-depth`'s
//! `onnx_model` test records for the same frame in-process. The test needs
//! the model in `DP2_TEST_MODEL` and ONNX Runtime in `ORT_DYLIB_PATH`; the
//! `inference-child` check provides both.

#![cfg(target_os = "linux")]

use std::{
    env, fs,
    os::{
        fd::AsFd,
        unix::fs::{PermissionsExt, symlink},
    },
    path::PathBuf,
    process::Command,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::Duration,
};

use assert_matches::assert_matches;
use dp2_core::{
    Colormap, DepthError, DepthEstimator, DepthMap, DepthMapConfig, DeviceDepth, Dimensions,
    PixelFormat, SourceStop, VideoFrame, testing::FakeClock,
};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy, OnnxDepthPro2Estimator,
    RawDepth, RestartObserver, SharedDepth, SharedTensor, TensorSession, VariantCheck, VariantKind,
    VariantMaker, VariantOutcome, frame_to_nchw_f32,
};
use dp2_gpu::{
    DepthBufferPool, DepthMapPass, Frame, FrameLayout, GpuContext, GpuPolicy, LazyGpuContext,
    Preprocessor,
};
use dp2_graph::{Model, Overflow};
use dp2_inference::{
    Backoff, ChildVariantMaker, InferenceError, OutcomeRecorder, RemoteSession, SupervisedSession,
    VariantWorker,
};
use ndarray::{Array4, ArrayView4};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The `dp2` binary that this test builds, which the sessions start as
/// `dp2 infer`.
fn dp2_executable() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_dp2"))
}

/// Depth Pro 2 Small from `DP2_TEST_MODEL` on the CPU provider. The child
/// gets the CPU provider, so this process never opens Vulkan.
fn child_config() -> Result<DepthPro2Config, Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    Ok(DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model)
    })
}

/// The frame of `dp2-depth`'s `onnx_model` test: red, green and blue vary
/// across, down and diagonally.
fn synthetic_frame() -> VideoFrame {
    let (width, height) = (640_usize, 480_usize);
    let mut pixels = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                u8::try_from(x * 255 / (width - 1)).expect("within a byte"),
                u8::try_from(y * 255 / (height - 1)).expect("within a byte"),
                u8::try_from((x + y) % 256).expect("within a byte"),
            ]);
        }
    }
    VideoFrame::packed(
        Dimensions::new(640, 480).expect("640x480 is valid"),
        PixelFormat::Rgb8,
        0,
        0,
        pixels,
    )
    .expect("a 640x480 RGB frame")
}

/// The depth in centimetres at a grid of four columns and three rows.
fn centimetre_grid(values: &[f32]) -> Vec<i64> {
    let (width, height) = (640, 480);
    let mut grid = Vec::new();
    for row in 0..3 {
        for column in 0..4 {
            let x = width * (2 * column + 1) / 8;
            let y = height * (2 * row + 1) / 6;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "depths are a few metres, far inside i64's range"
            )]
            grid.push((values[y * width + x] * 100.0).round() as i64);
        }
    }
    grid
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn the_child_gives_the_same_depth_as_the_daemon() -> Result<(), Box<dyn std::error::Error>> {
    let session = RemoteSession::start(&dp2_executable(), &child_config()?)?;
    let mut estimator =
        OnnxDepthPro2Estimator::with_session(session, &FocalLengthPolicy::default());

    let depth = estimator.estimate(&synthetic_frame())?;

    assert_eq!(
        centimetre_grid(depth.values_meters()),
        [67, 72, 77, 79, 68, 73, 77, 80, 69, 73, 78, 81]
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_session_can_be_dropped_inside_an_async_task() -> Result<(), Box<dyn std::error::Error>> {
    let session = RemoteSession::start(&dp2_executable(), &child_config()?)?;

    // The daemon replaces a model's estimator inside an async task, which
    // drops the old session there.
    tokio::runtime::Runtime::new()?.block_on(async move { drop(session) });
    Ok(())
}

/// Runs Depth Pro 2 Small on `MIGraphX` over the GPU preprocessing's tensor:
/// once from the exported DMA-BUF, once from the slot, and once with a
/// regular file in place of the DMA-BUF, which HIP cannot import.
#[test]
#[ignore = "needs an AMD GPU and AMD's MIGraphX plugin in DP2_TEST_MIGRAPHX_PLUGIN"]
fn a_migraphx_child_reads_the_tensor_from_the_daemons_gpu() -> Result<(), Box<dyn std::error::Error>>
{
    let plugin =
        env::var_os("DP2_TEST_MIGRAPHX_PLUGIN").ok_or("DP2_TEST_MIGRAPHX_PLUGIN is not set")?;
    let context = GpuContext::new()?;
    let config = DepthPro2Config {
        execution_provider: ExecutionProviderPreference::Migraphx,
        provider_libraries: vec![PathBuf::from(plugin)],
        compiled_model_dir: env::var_os("DP2_TEST_COMPILED_MODEL_DIR").map(PathBuf::from),
        gpu_address: context.pci_address(),
        ..child_config()?
    };
    let mut session = RemoteSession::start(&dp2_executable(), &config)?;
    let size = Dimensions::new(640, 480)?;
    let mut preprocessor = Preprocessor::new_exported(&context, FrameLayout::Rgba8, size, size)?;
    let rgba: Vec<u8> = synthetic_frame()
        .data()?
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[red, green, blue]| [red, green, blue, 255])
        .collect();
    preprocessor.run(&Frame::new(FrameLayout::Rgba8, size, &rgba)?)?;
    let pixels = ArrayView4::from_shape((1, 3, 480, 640), preprocessor.tensor())?;
    let exported = preprocessor
        .exported_tensor()
        .ok_or("the preprocessor exported no tensor")?;
    let not_a_dma_buf = tempfile::tempfile()?;
    not_a_dma_buf.set_len(u64::try_from(exported.len())?)?;

    let focal_length_px = Some(500.0);

    let from_gpu = session.try_infer_shared(
        &pixels,
        Some(SharedTensor::new(exported.dma_buf(), exported.len())),
        focal_length_px,
    )?;
    let imported = session.reads_shared_tensors();
    let from_slot = session.try_infer(&pixels, focal_length_px)?;
    let declined = session.try_infer_shared(
        &pixels,
        Some(SharedTensor::new(not_a_dma_buf.as_fd(), exported.len())),
        focal_length_px,
    )?;

    // A diff of two whole depth maps would need hundreds of gigabytes.
    assert_eq!(
        (
            imported,
            session.reads_shared_tensors(),
            centimetre_grid(&from_gpu.values_meters),
            from_gpu.focal_length_px,
            close(&from_gpu, &from_slot),
            close(&from_gpu, &declined),
        ),
        (
            true,
            false,
            centimetre_grid(&from_slot.values_meters),
            from_slot.focal_length_px,
            true,
            true,
        )
    );
    Ok(())
}

/// Runs Depth Pro 2 Small on `MIGraphX` and has it write the depth into
/// depth buffers of the daemon's GPU: twice, into two buffers, and once with
/// a regular file in place of a buffer, which HIP cannot import. Two passes
/// then read the first buffer on the GPU: one at the map's size, and one at a
/// larger size, which resizes the map.
#[test]
#[ignore = "needs an AMD GPU and AMD's MIGraphX plugin in DP2_TEST_MIGRAPHX_PLUGIN"]
fn a_migraphx_child_writes_the_depth_into_the_daemons_gpu() -> Result<(), Box<dyn std::error::Error>>
{
    let plugin =
        env::var_os("DP2_TEST_MIGRAPHX_PLUGIN").ok_or("DP2_TEST_MIGRAPHX_PLUGIN is not set")?;
    let context = GpuContext::new()?;
    let config = DepthPro2Config {
        execution_provider: ExecutionProviderPreference::Migraphx,
        provider_libraries: vec![PathBuf::from(plugin)],
        compiled_model_dir: env::var_os("DP2_TEST_COMPILED_MODEL_DIR").map(PathBuf::from),
        gpu_address: context.pci_address(),
        ..child_config()?
    };
    let mut session = RemoteSession::start(&dp2_executable(), &config)?;
    let size = Dimensions::new(640, 480)?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), size)?;
    let pixels = pixels.view();
    let mut pool = DepthBufferPool::new(&context, size)?;
    let not_a_dma_buf = tempfile::tempfile()?;
    not_a_dma_buf.set_len(640 * 480 * 4)?;
    let focal_length_px = Some(500.0);
    let from_slot = session.try_infer(&pixels, focal_length_px)?;

    // The test keeps the first buffer, so the pool lends another.
    let first = pool.lend()?.ok_or("no depth buffer is free")?;
    let output = SharedTensor::new(first.dma_buf(), first.byte_len());
    let written = session.try_infer_to_shared(&pixels, None, output, focal_length_px)?;
    pool.take_back(&first)?;
    let second = pool.lend()?.ok_or("no second depth buffer is free")?;
    let output = SharedTensor::new(second.dma_buf(), second.byte_len());
    let written_again = session.try_infer_to_shared(&pixels, None, output, focal_length_px)?;
    pool.take_back(&second)?;
    let offered = TensorSession::writes_shared_tensors(&session);
    let output = SharedTensor::new(not_a_dma_buf.as_fd(), 640 * 480 * 4);
    let declined = session.try_infer_to_shared(&pixels, None, output, focal_length_px)?;

    let in_buffer = |buffer: &dyn DeviceDepth| RawDepth {
        values_meters: buffer.download(),
        focal_length_px: from_slot.focal_length_px,
    };
    let (in_first, in_second) = (in_buffer(first.as_ref()), in_buffer(second.as_ref()));
    // The pass copies the first map on the GPU and uploads the second from
    // host memory.
    let colours = DepthMapConfig {
        colormap: Colormap::Turbo,
        range: None,
        invert: false,
    };
    let on_device = DepthMap::on_device(size, first, 500.0)?;
    let in_host = DepthMap::from_shared(size, in_first.values_meters.clone(), 500.0)?;
    let mut pass = DepthMapPass::new(&context, FrameLayout::Rgba8, size)?;
    let copied = pass.run(&on_device, &colours)?.bytes()?.to_vec();
    let uploaded = pass.run(&in_host, &colours)?.bytes()?.to_vec();
    let mut larger = DepthMapPass::new(&context, FrameLayout::Rgba8, Dimensions::new(1280, 720)?)?;
    let copied_and_resized = larger.run(&on_device, &colours)?.bytes()?.to_vec();
    let uploaded_and_resized = larger.run(&in_host, &colours)?.bytes()?.to_vec();

    let written_focal = SharedDepth::Written {
        focal_length_px: from_slot.focal_length_px,
    };
    // A diff of two whole depth maps would need hundreds of gigabytes.
    assert_eq!(
        (
            (written, written_again),
            (offered, TensorSession::writes_shared_tensors(&session)),
            centimetre_grid(&in_first.values_meters),
            (close(&in_first, &from_slot), close(&in_second, &from_slot)),
            matches!(&declined, SharedDepth::Host(depth) if close(depth, &from_slot)),
            (
                copied == uploaded,
                copied.iter().any(|byte| *byte != copied[0])
            ),
            (
                copied_and_resized.len(),
                copied_and_resized == uploaded_and_resized
            ),
        ),
        (
            (written_focal.clone(), written_focal),
            (true, false),
            centimetre_grid(&from_slot.values_meters),
            (true, true),
            true,
            (true, true),
            (1280 * 720 * 4, true),
        )
    );
    Ok(())
}

/// Whether every depth of `a` is within 10 µm of the depth of `b`.
/// `MIGraphX` gives depths that differ by up to about 0.6 µm between runs
/// over the same input.
fn close(a: &RawDepth, b: &RawDepth) -> bool {
    a.values_meters
        .iter()
        .zip(b.values_meters.iter())
        .all(|(a, b)| (a - b).abs() <= 1e-5)
}

/// A [`RestartObserver`] that records what the session reported.
#[derive(Default)]
struct SpyRestarts(Mutex<Vec<&'static str>>);

impl SpyRestarts {
    fn record(&self, event: &'static str) {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(event);
    }

    fn events(&self) -> Vec<&'static str> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl RestartObserver for SpyRestarts {
    fn restarting(&self) {
        self.record("restarting");
    }

    fn restarted(&self, _execution_provider: dp2_core::ExecutionProvider) {
        self.record("restarted");
    }

    fn closed(&self) {
        self.record("closed");
    }
}

/// What a call to a supervised session gave.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Depth,
    Restarting,
    DeadlineExceeded,
    Failed,
}

impl From<Result<RawDepth, DepthError>> for Outcome {
    fn from(result: Result<RawDepth, DepthError>) -> Self {
        match result {
            Ok(_) => Self::Depth,
            Err(DepthError::Inference(cause)) => match cause.downcast_ref::<InferenceError>() {
                Some(InferenceError::Restarting) => Self::Restarting,
                Some(InferenceError::DeadlineExceeded { .. }) => Self::DeadlineExceeded,
                _ => Self::Failed,
            },
            Err(_) => Self::Failed,
        }
    }
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_killed_child_is_started_again_after_the_backoff() -> Result<(), Box<dyn std::error::Error>> {
    let clock = Arc::new(FakeClock::with_step(Duration::ZERO));
    let restarts = Arc::new(SpyRestarts::default());
    let mut session = SupervisedSession::start(
        &dp2_executable(),
        &child_config()?,
        clock.clone(),
        restarts.clone(),
        OutcomeRecorder::disabled(),
    )?;
    let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    // Depth Pro 2 Small takes the focal length as an input.
    let focal_length_px = Some(500.0);
    let first = session.pid().ok_or("the first child has no process ID")?;

    let killed = Command::new("kill")
        .args(["-KILL", &first.to_string()])
        .status()?;
    let outcomes = [
        Outcome::from(session.infer(&pixels.view(), focal_length_px)),
        Outcome::from(session.infer(&pixels.view(), focal_length_px)),
    ];
    clock.advance(Backoff::FIRST);
    let restarted = Outcome::from(session.infer(&pixels.view(), focal_length_px));
    let second = session.pid().ok_or("the second child has no process ID")?;

    assert_eq!(
        (
            killed.success(),
            outcomes,
            restarted,
            first == second,
            restarts.events()
        ),
        (
            true,
            [Outcome::Failed, Outcome::Restarting],
            Outcome::Depth,
            false,
            vec!["restarting", "restarted"]
        )
    );
    Ok(())
}

/// A widescreen frame makes the session start a child with the model
/// rewritten for 22 rows of 40 patches. A frame of the exported shape brings
/// the exported grid back, with the recorded depth.
#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_supervised_session_fits_the_models_grid_to_the_shape_of_the_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let restarts = Arc::new(SpyRestarts::default());
    let session = SupervisedSession::start(
        &dp2_executable(),
        &child_config()?,
        Arc::new(FakeClock::with_step(Duration::ZERO)),
        restarts.clone(),
        OutcomeRecorder::disabled(),
    )?;
    let mut estimator =
        OnnxDepthPro2Estimator::with_session(session, &FocalLengthPolicy::default());
    let widescreen = VideoFrame::packed(
        Dimensions::new(1280, 720)?,
        PixelFormat::Rgb8,
        0,
        0,
        vec![128; 1280 * 720 * 3],
    )?;

    let exported = estimator.estimate(&synthetic_frame())?;
    let wide = estimator.estimate(&widescreen)?;
    let wide_again = estimator.estimate(&widescreen)?;
    let back = estimator.estimate(&synthetic_frame())?;

    assert_eq!(
        (
            [
                exported.dimensions(),
                wide.dimensions(),
                wide_again.dimensions()
            ],
            centimetre_grid(back.values_meters()),
            restarts.events(),
        ),
        (
            [
                Dimensions::new(640, 480)?,
                Dimensions::new(640, 352)?,
                Dimensions::new(640, 352)?
            ],
            vec![67, 72, 77, 79, 68, 73, 77, 80, 69, 73, 78, 81],
            vec!["restarting", "restarted", "restarting", "restarted"],
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_released_session_stops_its_child_and_starts_one_for_the_next_frame()
-> Result<(), Box<dyn std::error::Error>> {
    let restarts = Arc::new(SpyRestarts::default());
    let mut session = SupervisedSession::start(
        &dp2_executable(),
        &child_config()?,
        Arc::new(FakeClock::with_step(Duration::ZERO)),
        restarts.clone(),
        OutcomeRecorder::disabled(),
    )?;
    let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    let first = session.pid().ok_or("the first child has no process ID")?;

    session.release();
    let first_runs = Command::new("kill")
        .args(["-0", &first.to_string()])
        .status()?
        .success();
    let released = (session.pid(), first_runs, restarts.events());
    let reloaded = Outcome::from(session.infer(&pixels.view(), Some(500.0)));
    let second = session.pid().ok_or("the second child has no process ID")?;
    session.release();
    drop(session);

    assert_eq!(
        (released, reloaded, first == second, restarts.events()),
        (
            (None, false, vec![]),
            Outcome::Depth,
            false,
            vec!["restarting", "restarted"]
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_hung_child_is_killed_at_the_deadline() -> Result<(), Box<dyn std::error::Error>> {
    let clock = Arc::new(FakeClock::with_step(Duration::ZERO));
    let mut session = SupervisedSession::start(
        &dp2_executable(),
        &child_config()?,
        clock.clone(),
        Arc::new(SpyRestarts::default()),
        OutcomeRecorder::disabled(),
    )?;
    let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    let focal_length_px = Some(500.0);
    let first = session.pid().ok_or("the first child has no process ID")?;

    // The deadline ignores the first call and measures the second.
    let measured = [
        Outcome::from(session.infer(&pixels.view(), focal_length_px)),
        Outcome::from(session.infer(&pixels.view(), focal_length_px)),
    ];
    let stopped = Command::new("kill")
        .args(["-STOP", &first.to_string()])
        .status()?;
    let hung = Outcome::from(session.infer(&pixels.view(), focal_length_px));
    clock.advance(Backoff::FIRST);
    let restarted = Outcome::from(session.infer(&pixels.view(), focal_length_px));
    let second = session.pid().ok_or("the second child has no process ID")?;

    assert_eq!(
        (
            measured,
            stopped.success(),
            hung,
            restarted,
            first == second
        ),
        (
            [Outcome::Depth, Outcome::Depth],
            true,
            Outcome::DeadlineExceeded,
            Outcome::Depth,
            false
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_worker_calibrates_the_model_in_a_child() -> Result<(), Box<dyn std::error::Error>> {
    let config = child_config()?;
    let model = Model::load(&config.model_path)?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), Dimensions::new(640, 480)?)?;
    let mut worker = VariantWorker::start(&dp2_executable())?;

    let calibration = worker.calibrate(&config, &[pixels.view()], Some(500.0))?;

    let expected = vec![
        "node_MatMul_250".to_owned(),
        "node_Softmax_251".to_owned(),
        "node_scaled_dot_product_attention".to_owned(),
    ];
    assert_eq!(
        (
            model.single_precision_nodes(&calibration.magnitudes, Overflow::Protected)?,
            calibration.single_precision,
            calibration.single_precision_in_range
        ),
        (expected.clone(), expected, Vec::new())
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_half_precision_variant_passes_only_when_it_is_ten_percent_faster()
-> Result<(), Box<dyn std::error::Error>> {
    let config = child_config()?;
    let dir = tempfile::tempdir()?;
    let variant = dir.path().join("variant.onnx");

    let outcome = ChildVariantMaker::new(dp2_executable()).make(
        &config,
        VariantKind::HalfPrecision,
        &[Arc::new(synthetic_frame())],
        &variant,
    )?;

    // Whether half precision is faster on the CPU provider depends on the
    // processor, so either outcome is valid; the measured times decide it.
    let ten_percent_faster =
        |original: Duration, variant: Duration| variant.as_nanos() * 10 <= original.as_nanos() * 9;
    match outcome {
        VariantOutcome::Passed {
            single_precision,
            speed,
        } => assert_eq!(
            (
                single_precision,
                ten_percent_faster(speed.original_median, speed.variant_median)
            ),
            // The CPU provider computes the first block's attention scores,
            // which overflow half precision, in single precision itself.
            (Vec::<String>::new(), true)
        ),
        VariantOutcome::Rejected(VariantCheck::TooSlow {
            original_median,
            variant_median,
        }) => assert!(!ten_percent_faster(original_median, variant_median)),
        rejected @ VariantOutcome::Rejected(_) => {
            return Err(
                format!("the variant failed a check other than speed: {rejected:?}").into(),
            );
        }
    }
    Ok(())
}

/// The scores of Depth Pro 2 Small's first attention block overflow half
/// precision. `MIGraphX` computes the attention blocks that it compiles as
/// one kernel in single precision itself, so its variant needs no
/// single-precision nodes.
#[test]
#[ignore = "needs an AMD GPU and AMD's MIGraphX plugin in DP2_TEST_MIGRAPHX_PLUGIN"]
fn a_migraphx_variant_leaves_the_attention_scores_to_migraphx()
-> Result<(), Box<dyn std::error::Error>> {
    let plugin =
        env::var_os("DP2_TEST_MIGRAPHX_PLUGIN").ok_or("DP2_TEST_MIGRAPHX_PLUGIN is not set")?;
    let context = GpuContext::new()?;
    let config = DepthPro2Config {
        execution_provider: ExecutionProviderPreference::Migraphx,
        provider_libraries: vec![PathBuf::from(plugin)],
        compiled_model_dir: env::var_os("DP2_TEST_COMPILED_MODEL_DIR").map(PathBuf::from),
        gpu_address: context.pci_address(),
        ..child_config()?
    };
    let dir = tempfile::tempdir()?;

    let outcome = ChildVariantMaker::new(dp2_executable()).make(
        &config,
        VariantKind::HalfPrecision,
        &[Arc::new(synthetic_frame())],
        &dir.path().join("variant.onnx"),
    )?;

    assert_matches!(
        outcome,
        VariantOutcome::Passed { single_precision, .. } if single_precision.is_empty()
    );
    Ok(())
}

#[rstest]
#[case::variant(3)]
#[case::original_for_comparison(4)]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn shutdown_reaps_the_children_used_to_compare_variant_speed(
    #[case] stop_child: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = child_config()?;
    let dir = tempfile::tempdir()?;
    let fifo = dir.path().join("entered");
    assert!(Command::new("mkfifo").arg(&fifo).status()?.success());
    symlink(dp2_executable(), dir.path().join("dp2"))?;
    let executable = dir.path().join("infer");
    let path = env::var_os("PATH").ok_or("PATH is unset")?;
    let sh = env::split_paths(&path)
        .map(|dir| dir.join("sh"))
        .find(|path| path.is_file())
        .ok_or("could not find sh")?;
    fs::write(
        &executable,
        format!(
            r#"#!{}
dir=${{0%/*}}
echo "$$" >> "$dir/children"
if [ "$(wc -l < "$dir/children")" -eq {stop_child} ]; then
    echo "$$" > "$dir/entered"
    kill -STOP "$$"
fi
exec "$dir/dp2" "$@"
"#,
            sh.display(),
        ),
    )?;
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o700))?;

    let shutdown = SourceStop::new();
    let maker = ChildVariantMaker::new(executable).with_shutdown(shutdown.clone());
    let output = dir.path().join("variant.onnx");
    let (done_tx, done_rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        let result = maker.make(
            &config,
            VariantKind::HalfPrecision,
            &[Arc::new(synthetic_frame())],
            &output,
        );
        let _ = done_tx.send(result);
    });

    let entered = Command::new("timeout")
        .args(["90", "cat"])
        .arg(&fifo)
        .output();
    shutdown.request();
    let outcome = done_rx.recv_timeout(Duration::from_secs(5));
    if outcome.is_err()
        && let Ok(entered) = &entered
        && let Ok(pid) = std::str::from_utf8(&entered.stdout)
        && let Ok(pid) = pid.trim().parse::<u32>()
    {
        Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status()?;
    }
    worker.join().expect("variant job thread panicked");

    assert!(
        entered?.status.success(),
        "the child did not reach the gate"
    );
    assert_matches!(
        outcome?,
        Err(DepthError::Inference(cause))
            if matches!(cause.downcast_ref(), Some(InferenceError::Cancelled))
    );
    let children = fs::read_to_string(dir.path().join("children"))?;
    let reaped: Vec<bool> = children
        .lines()
        .map(|pid| !PathBuf::from("/proc").join(pid).exists())
        .collect();
    assert_eq!(reaped, vec![true; stop_child]);
    Ok(())
}
