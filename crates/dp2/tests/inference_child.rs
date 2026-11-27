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
    env,
    path::PathBuf,
    process::Command,
    sync::{Arc, Mutex},
    time::Duration,
};

use assert_matches::assert_matches;
use dp2_core::{
    DepthError, DepthEstimator, Dimensions, PixelFormat, VideoFrame, testing::FakeClock,
};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy, OnnxDepthPro2Estimator,
    RawDepth, RestartObserver, TensorSession, VariantCheck, frame_to_nchw_f32,
};
use dp2_gpu::{GpuPolicy, LazyGpuContext};
use dp2_graph::Model;
use dp2_inference::{
    Backoff, InferenceError, OutcomeRecorder, RemoteSession, SupervisedSession, VariantWorker,
};
use ndarray::Array4;
use pretty_assertions::assert_eq;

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

    let magnitudes = worker.calibrate(&config, &[pixels.view()], Some(500.0))?;

    assert_eq!(
        model.single_precision_nodes(&magnitudes)?,
        ["node_MatMul_250", "node_Softmax_251"]
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the inference-child check provides"]
fn a_calibrated_half_precision_variant_passes_its_check_on_the_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    let config = child_config()?;
    let model = Model::load(&config.model_path)?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), Dimensions::new(640, 480)?)?;
    let mut worker = VariantWorker::start(&dp2_executable())?;
    let magnitudes = worker.calibrate(&config, &[pixels.view()], Some(500.0))?;
    let dir = tempfile::tempdir()?;
    let variant = dir.path().join("variant.onnx");

    worker.convert(
        &config.model_path,
        std::fs::File::create(&variant)?,
        &model.single_precision_nodes(&magnitudes)?,
    )?;
    let reference =
        RemoteSession::start(&dp2_executable(), &config)?.try_infer(&pixels.view(), Some(500.0))?;
    let converted = RemoteSession::start(
        &dp2_executable(),
        &DepthPro2Config {
            model_path: variant,
            ..config.clone()
        },
    )?
    .try_infer(&pixels.view(), Some(500.0))?;

    assert_matches!(
        VariantCheck::compare(&reference.values_meters, &converted.values_meters),
        VariantCheck::Passed { .. }
    );
    Ok(())
}
