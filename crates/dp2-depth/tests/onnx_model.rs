// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Runs Depth Pro 2 Small on ONNX Runtime's CPU provider and compares the
//! depth with values recorded from an earlier run. The test needs the model
//! in `DP2_TEST_MODEL`, its streaming graph in `DP2_TEST_STREAMING_MODEL`, and
//! ONNX Runtime in `ORT_DYLIB_PATH`; the `depth-model` check provides them.

use std::{collections::BTreeMap, env, path::PathBuf, ptr::NonNull};

use dp2_core::{DepthEstimator, Dimensions, PixelFormat, VideoFrame};
use dp2_depth::{
    ActivationProbe, DepthPro2Config, DepthSession, DeviceTensor, ExecutionProviderPreference,
    ModelInput, OnnxDepthPro2Estimator, RawDepth, StateDtype, StateMemory, frame_to_nchw_f32,
    load_onnx_runtime, state_output_name,
};
use dp2_gpu::{GpuPolicy, LazyGpuContext};
use dp2_graph::{Model, Overflow, PatchGrid};
use pretty_assertions::assert_eq;

/// A 640x480 frame whose red, green and blue channels vary across, down and
/// diagonally, so the model sees structure at every scale.
fn synthetic_frame() -> VideoFrame {
    shifted_frame(0)
}

/// The synthetic frame with its pattern moved `shift` pixels to the left, so
/// consecutive frames of a streaming test differ.
fn shifted_frame(shift: usize) -> VideoFrame {
    let (width, height) = (640_usize, 480_usize);
    let mut pixels = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for column in 0..width {
            let x = (column + shift) % width;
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
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn depth_pro_2_small_gives_the_recorded_depth() -> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model)
    };
    load_onnx_runtime(&config)?;
    let mut estimator = OnnxDepthPro2Estimator::from_config(&config)?;

    let depth = estimator.estimate(&synthetic_frame())?;

    let grid = centimetre_grid(depth.values_meters());
    assert_eq!(grid, [67, 72, 77, 79, 68, 73, 77, 80, 69, 73, 78, 81]);
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn fused_attention_gives_the_same_depth_on_the_cpu() -> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let source = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(source)
    };
    let dir = tempfile::tempdir()?;
    let fused_path = dir.path().join("fused.onnx");
    let mut model = Model::load(&config.model_path)?;
    let signature = model.interface()?;
    let fused = model.fuse_webgpu_attention()?;
    assert_eq!((fused, model.interface()?), (12, signature));
    model.save(&fused_path)?;
    drop(model);

    load_onnx_runtime(&config)?;
    let frame = synthetic_frame();
    let mut original = OnnxDepthPro2Estimator::from_config(&config)?;
    let expected = original.estimate(&frame)?;
    let mut fused = OnnxDepthPro2Estimator::from_config(&DepthPro2Config {
        model_path: fused_path,
        ..config
    })?;
    let actual = fused.estimate(&frame)?;
    let max_relative_error = expected
        .values_meters()
        .iter()
        .zip(actual.values_meters())
        .map(|(&expected, &actual)| {
            if !(expected.is_finite() && actual.is_finite()) {
                return f32::INFINITY;
            }
            (expected - actual).abs() / expected.abs().max(f32::EPSILON)
        })
        .fold(0.0, f32::max);
    assert_eq!(actual.values_meters().len(), expected.values_meters().len());
    assert!(
        max_relative_error <= 1e-4,
        "maximum relative depth error was {max_relative_error}"
    );
    Ok(())
}

/// Rewrites both models for a 16:9 grid of patches, and the first model
/// back to its own grid. The round trip must give the recorded depth, which
/// shows that the rewrite computes the position tables as the exporter did
/// and restores every size. The synthetic frame has no depth cues, so the
/// test does not compare the depth at the two grids.
#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn a_model_rewritten_for_another_grid_and_back_gives_the_recorded_depth()
-> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let source = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let streaming = PathBuf::from(
        env::var_os("DP2_TEST_STREAMING_MODEL").ok_or("DP2_TEST_STREAMING_MODEL is not set")?,
    );
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(source)
    };
    let widescreen = PatchGrid {
        rows: 22,
        columns: 40,
    };
    let dir = tempfile::tempdir()?;
    let (wide_path, back_path, wide_stream_path) = (
        dir.path().join("wide.onnx"),
        dir.path().join("back.onnx"),
        dir.path().join("wide-stream.onnx"),
    );
    let model = Model::load(&config.model_path)?;
    let exported = model.patch_grid()?;
    let wide = model.to_patch_grid(widescreen)?;
    wide.save(&wide_path)?;
    wide.to_patch_grid(exported)?.save(&back_path)?;
    Model::load(&streaming)?
        .to_patch_grid(widescreen)?
        .save(&wide_stream_path)?;
    drop((model, wide));

    load_onnx_runtime(&config)?;
    let frame = synthetic_frame();
    let depth_of = |model_path: PathBuf| {
        OnnxDepthPro2Estimator::from_config(&DepthPro2Config {
            model_path,
            ..config.clone()
        })?
        .estimate(&frame)
    };
    let back = depth_of(back_path)?;
    let wide = depth_of(wide_path)?;
    let (streamed, _) = streamed_depths(&wide_stream_path, StateMemory::Host)?;

    let usable = |values: &[f32]| {
        values
            .iter()
            .all(|metres| metres.is_finite() && *metres > 0.0)
    };
    let streamed: Vec<(usize, bool)> = streamed
        .iter()
        .map(|depth| (depth.values_meters.len(), usable(&depth.values_meters)))
        .collect();
    assert_eq!(
        (
            exported,
            centimetre_grid(back.values_meters()),
            (wide.dimensions(), usable(wide.values_meters())),
            streamed,
        ),
        (
            PatchGrid {
                rows: 30,
                columns: 40
            },
            vec![67, 72, 77, 79, 68, 73, 77, 80, 69, 73, 78, 81],
            (Dimensions::new(640, 352)?, true),
            vec![(640 * 352, true); 6],
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
#[expect(
    unsafe_code,
    reason = "a device tensor describes memory that only its creator can vouch for"
)]
fn a_tensor_in_device_memory_gives_the_same_depth() -> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model)
    };
    load_onnx_runtime(&config)?;
    let mut session = DepthSession::load(&config)?;
    let mut pixels = frame_to_nchw_f32(&synthetic_frame(), session.graph_spec().input_dimensions)?;
    let from_host = session.infer(&pixels.view(), Some(500.0))?;

    let len = pixels.len();
    let values = pixels
        .as_slice_mut()
        .ok_or("the tensor is not contiguous")?;
    let pointer = NonNull::new(values.as_mut_ptr().cast()).ok_or("null pointer")?;
    // SAFETY: the session runs on the CPU provider, whose device memory is
    // host memory, and nothing writes the tensor while the session runs.
    let tensor = unsafe { DeviceTensor::new(pointer, len) };
    let from_device = session.infer_in_device_memory(&tensor, Some(500.0))?;

    assert_eq!(from_device, from_host);
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
#[expect(
    unsafe_code,
    reason = "a device tensor describes memory that only its creator can vouch for"
)]
fn a_session_writes_the_same_depth_into_device_memory() -> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model)
    };
    load_onnx_runtime(&config)?;
    let mut session = DepthSession::load(&config)?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), session.graph_spec().input_dimensions)?;
    let from_host = session.infer(&pixels.view(), Some(500.0))?;

    let mut values = vec![0.0_f32; from_host.values_meters.len()];
    let pointer = NonNull::new(values.as_mut_ptr().cast()).ok_or("null pointer")?;
    // SAFETY: the session runs on the CPU provider, whose device memory is
    // host memory, and nothing else uses `values` while the session runs.
    let mut output = unsafe { DeviceTensor::new(pointer, values.len()) };
    let focal_length_px =
        session.infer_into(ModelInput::Host(&pixels.view()), &mut output, Some(500.0))?;

    let into_device = RawDepth {
        values_meters: values.into(),
        focal_length_px,
    };
    assert_eq!(into_device, from_host);
    Ok(())
}

/// Runs six frames through a streaming session that was asked to keep its
/// state in `state_memory`, with a reset before the last frame, and returns
/// the depths with where the session kept the state. Five frames are more
/// than the graph's window of four, and the reset checks that the session
/// starts again from an empty window.
fn streamed_depths(
    model: &std::path::Path,
    state_memory: StateMemory,
) -> Result<(Vec<RawDepth>, StateMemory), Box<dyn std::error::Error>> {
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        state_memory,
        ..DepthPro2Config::new(model)
    };
    load_onnx_runtime(&config)?;
    let mut session = DepthSession::load(&config)?;
    let dimensions = session.graph_spec().input_dimensions;
    let mut depths = Vec::new();
    for shift in [0, 40, 80, 120, 160, 0] {
        if depths.len() == 5 {
            session.reset();
        }
        let pixels = frame_to_nchw_f32(&shifted_frame(shift), dimensions)?;
        depths.push(session.infer(&pixels.view(), Some(500.0))?);
    }
    Ok((depths, session.state_memory()))
}

#[test]
#[ignore = "needs a streaming Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn a_streaming_session_gives_the_same_depth_with_its_state_in_device_memory()
-> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(
        env::var_os("DP2_TEST_STREAMING_MODEL").ok_or("DP2_TEST_STREAMING_MODEL is not set")?,
    );

    let (in_host_memory, host) = streamed_depths(&model, StateMemory::Host)?;
    let (in_device_memory, device) = streamed_depths(&model, StateMemory::Device)?;

    assert_eq!(
        (
            host,
            device,
            in_device_memory.len(),
            in_device_memory == in_host_memory
        ),
        (StateMemory::Host, StateMemory::Device, 6, true)
    );
    assert_eq!(in_host_memory[5], in_host_memory[0]);
    assert_ne!(in_host_memory[4], in_host_memory[0]);
    Ok(())
}

/// A plugin frees a tensor in its device's memory through an allocator that
/// belongs to its session. The WebGPU plugin crashes when the tensor is
/// released after the session.
#[test]
#[ignore = "needs a streaming Depth Pro 2 model, a GPU and the WebGPU plugin in DP2_TEST_WEBGPU_PLUGIN"]
fn a_webgpu_session_releases_its_state_before_the_session() -> Result<(), Box<dyn std::error::Error>>
{
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(
        env::var_os("DP2_TEST_STREAMING_MODEL").ok_or("DP2_TEST_STREAMING_MODEL is not set")?,
    );
    let plugin =
        env::var_os("DP2_TEST_WEBGPU_PLUGIN").ok_or("DP2_TEST_WEBGPU_PLUGIN is not set")?;
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::WebGpu,
        provider_libraries: vec![PathBuf::from(plugin)],
        state_memory: StateMemory::Device,
        ..DepthPro2Config::new(model)
    };
    load_onnx_runtime(&config)?;
    let mut session = DepthSession::load(&config)?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), session.graph_spec().input_dimensions)?;
    // The second frame makes the session allocate both sets of state tensors.
    for _ in 0..2 {
        session.infer(&pixels.view(), Some(500.0))?;
    }
    let state_memory = session.state_memory();

    drop(session);

    assert_eq!(state_memory, StateMemory::Device);
    Ok(())
}

#[test]
#[ignore = "needs a streaming Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn a_half_precision_variant_passes_its_state_in_half_precision()
-> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model_path = PathBuf::from(
        env::var_os("DP2_TEST_STREAMING_MODEL").ok_or("DP2_TEST_STREAMING_MODEL is not set")?,
    );
    let model = Model::load(&model_path)?;
    let (inputs, _) = model.interface()?;
    let state: Vec<String> = inputs
        .iter()
        .filter_map(|input| Some([state_output_name(&input.name)?, input.name.clone()]))
        .flatten()
        .collect();
    let state: Vec<&str> = state.iter().map(String::as_str).collect();
    let dir = tempfile::tempdir()?;
    let variant_path = dir.path().join("variant.onnx");
    model
        .to_float16_with_boundary(&["MatMul", "Softmax"], &state)?
        .save(&variant_path)?;

    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model_path)
    };
    load_onnx_runtime(&config)?;
    let mut original = DepthSession::load(&config)?;
    let mut variant = DepthSession::load(&DepthPro2Config {
        model_path: variant_path,
        ..config
    })?;
    let dimensions = original.graph_spec().input_dimensions;
    let mut worst = 0.0_f32;
    for shift in [0, 40, 80] {
        let pixels = frame_to_nchw_f32(&shifted_frame(shift), dimensions)?;
        let expected = original.infer(&pixels.view(), Some(500.0))?;
        let actual = variant.infer(&pixels.view(), Some(500.0))?;
        let total: f32 = expected
            .values_meters
            .iter()
            .zip(actual.values_meters.iter())
            .map(|(expected, actual)| (actual - expected).abs() / expected)
            .sum();
        #[expect(clippy::cast_precision_loss, reason = "a pixel count fits in f32")]
        let mean = total / expected.values_meters.len() as f32;
        worst = worst.max(mean);
    }

    let state_types: Vec<StateDtype> = variant
        .graph_spec()
        .state_specs
        .iter()
        .map(|spec| spec.dtype)
        .collect();
    assert_eq!(
        (state_types, variant.state_memory(), worst < 0.01),
        (
            vec![StateDtype::F16; state.len() / 2],
            StateMemory::Device,
            true
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn calibration_keeps_the_first_attention_block_in_single_precision()
-> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model_path =
        PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let model = Model::load(&model_path)?;
    let floats: Vec<String> = model
        .intermediate_tensors()?
        .into_iter()
        .filter(|tensor| tensor.element_type == "FLOAT")
        .map(|tensor| tensor.name)
        .collect();
    let names: Vec<&str> = floats.iter().map(String::as_str).collect();
    let dir = tempfile::tempdir()?;
    let exposed = dir.path().join("exposed.onnx");
    model.exposing(&names)?.save(&exposed)?;
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(exposed)
    };
    load_onnx_runtime(&config)?;
    let mut session = DepthSession::load(&config)?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), session.graph_spec().input_dimensions)?;

    let mut magnitudes = BTreeMap::new();
    session.calibrate(&pixels.view(), Some(500.0), &mut magnitudes)?;

    assert_eq!(
        model.single_precision_nodes(&magnitudes, Overflow::Protected)?,
        [
            "node_MatMul_250",
            "node_Softmax_251",
            "node_scaled_dot_product_attention"
        ]
    );
    Ok(())
}

#[test]
#[ignore = "needs a Depth Pro 2 model and ONNX Runtime, which the depth-model check provides"]
fn compares_operators_in_the_requested_order() -> Result<(), Box<dyn std::error::Error>> {
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model_path =
        PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let model = Model::load(&model_path)?;
    let outputs = ["val_253", "val_252"];
    let probes = model.isolating(&outputs)?;
    let (inputs, _) = probes.interface()?;
    let mut exposed = outputs.to_vec();
    exposed.extend(inputs.iter().map(|tensor| tensor.name.as_str()));
    let dir = tempfile::tempdir()?;
    let reference_path = dir.path().join("reference.onnx");
    let probe_path = dir.path().join("probes.onnx");
    model.exposing(&exposed)?.save(&reference_path)?;
    probes
        .to_float16(&["node_Softmax_251"])?
        .save(&probe_path)?;

    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(reference_path)
    };
    let mut reference = DepthSession::load(&config)?;
    let mut probes = ActivationProbe::load(&DepthPro2Config {
        model_path: probe_path,
        ..config
    })?;
    let pixels = frame_to_nchw_f32(&synthetic_frame(), reference.graph_spec().input_dimensions)?;
    let mut errors = outputs.map(|output| (output, 0.0));

    reference.measure_activations(&pixels.view(), Some(500.0), &mut probes, &mut errors)?;

    assert_eq!(
        errors.map(|(output, error)| (output, error < 1e-6)),
        [("val_253", true), ("val_252", true)]
    );
    Ok(())
}
