// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Runs Depth Pro 2 Small in a `dp2 infer` child on ONNX Runtime's CPU
//! provider, and compares the depth with the values that `dp2-depth`'s
//! `onnx_model` test records for the same frame in-process. The test needs
//! the model in `DP2_TEST_MODEL` and ONNX Runtime in `ORT_DYLIB_PATH`; the
//! `inference-child` check provides both.

#![cfg(target_os = "linux")]

use std::{env, path::PathBuf};

use dp2_core::{DepthEstimator, Dimensions, PixelFormat, VideoFrame};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy, OnnxDepthPro2Estimator,
};
use dp2_gpu::{GpuPolicy, LazyGpuContext};
use dp2_inference::RemoteSession;
use pretty_assertions::assert_eq;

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
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model)
    };
    let session =
        RemoteSession::start(PathBuf::from(env!("CARGO_BIN_EXE_dp2")).as_path(), &config)?;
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
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);
    let model = PathBuf::from(env::var_os("DP2_TEST_MODEL").ok_or("DP2_TEST_MODEL is not set")?);
    let config = DepthPro2Config {
        ort_dylib_path: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(model)
    };
    let session =
        RemoteSession::start(PathBuf::from(env!("CARGO_BIN_EXE_dp2")).as_path(), &config)?;

    // The daemon replaces a model's estimator inside an async task, which
    // drops the old session there.
    tokio::runtime::Runtime::new()?.block_on(async move { drop(session) });
    Ok(())
}
