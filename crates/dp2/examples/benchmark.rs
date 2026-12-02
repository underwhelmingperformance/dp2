// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Measures depth inference with one execution provider and model, and
//! compares its depth with the CPU provider's.
//!
//! The frames come from a video file, decoded by the same GStreamer player
//! that dp2 uses to import videos. The program prints one JSON object with
//! the timings and the difference from the reference.
//!
//! ```sh
//! cargo run --release -p dp2 --example benchmark -- \
//!     --video clip.webm --model depthpro2-s.onnx --provider webgpu \
//!     --provider-library libonnxruntime_providers_webgpu.so
//! ```

use std::{
    io::Write,
    num::NonZeroU32,
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};

use clap::Parser;
use dp2::GpuArg;
use dp2_core::{DepthEstimator, Dimensions, VideoFrame};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, OnnxDepthPro2Estimator, StageTimings,
    StateMemory, load_onnx_runtime,
};
use dp2_gpu::LazyGpuContext;
use dp2_pipewire::{GstVideoPlayer, PlaybackEvent, VideoPlayer};
use serde::Serialize;

#[derive(Debug, Parser)]
struct Args {
    /// The video file to take frames from.
    #[arg(long)]
    video: PathBuf,
    /// The model to measure.
    #[arg(long)]
    model: PathBuf,
    /// The model that the CPU provider runs for the reference depth. It
    /// defaults to `--model`.
    #[arg(long)]
    reference_model: Option<PathBuf>,
    /// The execution provider to measure.
    #[arg(long)]
    provider: ExecutionProviderPreference,
    /// Execution provider plugin libraries to register.
    #[arg(long)]
    provider_library: Vec<PathBuf>,
    /// The ONNX Runtime library to load.
    #[arg(long)]
    ort_dylib: Option<PathBuf>,
    /// A directory where execution providers keep compiled models.
    #[arg(long)]
    compiled_model_dir: Option<PathBuf>,
    /// The number of timed frames.
    #[arg(long, default_value_t = NonZeroU32::new(20).expect("20 is not zero"))]
    frames: NonZeroU32,
    /// The number of untimed frames that run first.
    #[arg(long, default_value_t = 2)]
    warmup: u32,
    /// Which Vulkan devices preprocess frames for the model.
    #[arg(long, value_enum, default_value_t = GpuArg::Hardware)]
    gpu: GpuArg,
    /// Keep a streaming model's temporal state in host memory, to measure
    /// what keeping it in the device's memory saves.
    #[arg(long)]
    host_state: bool,
}

#[derive(Debug, Serialize)]
struct Report {
    provider: String,
    model: PathBuf,
    host_state: bool,
    load_ms: f64,
    first_frame_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    worst_ms: f64,
    /// The median time of each stage of an estimate.
    preprocess_ms: f64,
    inference_ms: f64,
    resize_ms: f64,
    difference: Difference,
}

/// How far the measured depth is from the reference depth, over every pixel
/// of every timed frame.
#[derive(Debug, Serialize)]
struct Difference {
    /// The share of pixels whose measured depth is infinite or NaN.
    non_finite: f64,
    /// The mean and worst relative difference over the finite pixels.
    mean_relative: f64,
    worst_relative: f64,
    /// The share of pixels within a factor of 1.25 of the reference.
    delta1: f64,
    /// The share of pixels within a factor of 1.01 of the reference.
    within_one_percent: f64,
}

#[derive(Debug, thiserror::Error)]
enum BenchmarkError {
    #[error("the video ended after {0} frames")]
    VideoEnded(usize),
    #[error(transparent)]
    Depth(#[from] dp2_core::DepthError),
    #[error(transparent)]
    PipeWire(#[from] dp2_pipewire::PipeWireError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Dimensions(#[from] dp2_core::FrameError),
}

fn main() -> Result<(), BenchmarkError> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_env("DP2_LOG"))
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    LazyGpuContext::set_shared_policy(args.gpu.into());

    let total = usize::try_from(args.frames.get() + args.warmup).unwrap_or(usize::MAX);
    let frames = decode(&args, total)?;

    let config = |model: &PathBuf, provider| DepthPro2Config {
        ort_dylib_path: args.ort_dylib.clone(),
        execution_provider: provider,
        provider_libraries: args.provider_library.clone(),
        compiled_model_dir: args.compiled_model_dir.clone(),
        ..DepthPro2Config::new(model)
    };
    let measured = DepthPro2Config {
        state_memory: if args.host_state {
            StateMemory::Host
        } else {
            StateMemory::Device
        },
        ..config(&args.model, args.provider)
    };
    // ONNX Runtime must load before anything opens Vulkan, because the
    // Vulkan driver can bring an older libstdc++ into the process.
    load_onnx_runtime(&measured)?;

    let reference_model = args.reference_model.as_ref().unwrap_or(&args.model);
    let mut reference = OnnxDepthPro2Estimator::from_config(&config(
        reference_model,
        ExecutionProviderPreference::Cpu,
    ))?;
    let warmup = usize::try_from(args.warmup).unwrap_or(usize::MAX);
    // The reference runs the warm-up frames too, so a streaming model's
    // reference has seen the same earlier frames as the measured session.
    let expected = frames
        .iter()
        .map(|frame| reference.estimate(frame))
        .collect::<Result<Vec<_>, _>>()?
        .split_off(warmup);
    drop(reference);

    let loading = Instant::now();
    let mut estimator = OnnxDepthPro2Estimator::from_config(&measured)?;
    let load_ms = milliseconds(loading);

    let mut times = Vec::with_capacity(frames.len());
    let mut stages = Vec::with_capacity(expected.len());
    let mut depths = Vec::with_capacity(expected.len());
    for (index, frame) in frames.iter().enumerate() {
        let started = Instant::now();
        let depth = estimator.estimate(frame)?;
        times.push(milliseconds(started));
        if index >= warmup {
            depths.push(depth);
            stages.extend(estimator.last_timings());
        }
    }
    let stage_median = |stage: fn(&StageTimings) -> Duration| {
        let mut sorted: Vec<f64> = stages
            .iter()
            .map(|timings| stage(timings).as_secs_f64() * 1_000.0)
            .collect();
        sorted.sort_by(f64::total_cmp);
        percentile(&sorted, 0.5)
    };

    let first_frame_ms = times[0];
    let mut sorted = times[warmup..].to_vec();
    sorted.sort_by(f64::total_cmp);
    let report = Report {
        provider: args.provider.as_str().to_owned(),
        model: args.model.clone(),
        host_state: args.host_state,
        load_ms,
        first_frame_ms,
        median_ms: percentile(&sorted, 0.5),
        p95_ms: percentile(&sorted, 0.95),
        worst_ms: sorted.last().copied().unwrap_or_default(),
        preprocess_ms: stage_median(|timings| timings.preprocess),
        inference_ms: stage_median(|timings| timings.inference),
        resize_ms: stage_median(|timings| timings.resize),
        difference: difference(
            depths
                .iter()
                .flat_map(|depth| depth.values_meters().iter().copied()),
            expected
                .iter()
                .flat_map(|depth| depth.values_meters().iter().copied()),
        ),
    };
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &report)?;
    writeln!(stdout)?;
    Ok(())
}

/// Decodes the first `count` frames of the video at the model's input size.
fn decode(args: &Args, count: usize) -> Result<Vec<VideoFrame>, BenchmarkError> {
    let (sender, receiver) = mpsc::channel();
    let playback = GstVideoPlayer.play(
        &args.video,
        Dimensions::new(640, 480)?,
        Box::new(move |event| {
            let _ = sender.send(event);
        }),
    )?;
    let mut frames = Vec::with_capacity(count);
    while frames.len() < count {
        match receiver.recv() {
            Ok(PlaybackEvent::Frame(frame)) => frames.push(frame),
            Ok(PlaybackEvent::Ended) | Err(_) => {
                return Err(BenchmarkError::VideoEnded(frames.len()));
            }
        }
    }
    drop(playback);
    Ok(frames)
}

fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

/// Returns a percentile of `sorted` by the nearest-rank method: a `fraction`
/// of 0.5 gives the median and 0.95 the 95th percentile. `sorted` must be in
/// ascending order and must not be empty.
fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "the index of a short list of timings"
    )]
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index]
}

fn difference(
    measured: impl Iterator<Item = f32>,
    expected: impl Iterator<Item = f32>,
) -> Difference {
    let mut count = 0_u64;
    let mut non_finite = 0_u64;
    let mut relative_sum = 0.0;
    let mut worst_relative = 0.0_f64;
    let mut delta1 = 0_u64;
    let mut within_one_percent = 0_u64;
    for (measured, expected) in measured.zip(expected) {
        let (measured, expected) = (f64::from(measured), f64::from(expected));
        count += 1;
        if !measured.is_finite() {
            non_finite += 1;
            continue;
        }
        let relative = (measured - expected).abs() / expected.abs().max(1e-6);
        let ratio = (measured / expected.max(1e-6)).max(expected / measured.max(1e-6));
        relative_sum += relative;
        worst_relative = worst_relative.max(relative);
        delta1 += u64::from(ratio < 1.25);
        within_one_percent += u64::from(ratio < 1.01);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel counts are far below f64's exact range"
    )]
    let share = |n: u64| n as f64 / count.max(1) as f64;
    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel counts are far below f64's exact range"
    )]
    let finite = (count - non_finite).max(1) as f64;
    Difference {
        non_finite: share(non_finite),
        mean_relative: relative_sum / finite,
        worst_relative,
        delta1: share(delta1),
        within_one_percent: share(within_one_percent),
    }
}
