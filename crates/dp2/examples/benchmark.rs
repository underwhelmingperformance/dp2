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
//!
//! With `--baseline`, the program compares its report with a report that an
//! earlier run on the same machine printed, and fails if inference became
//! slower or less accurate than `--allowed-slowdown` and
//! `--allowed-difference` permit.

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
use serde::{Deserialize, Serialize};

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
    /// A report that an earlier run printed for the same provider and model
    /// on this machine. The program fails if this run is slower or less
    /// accurate than the limits allow.
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// The share by which the median frame time may exceed the baseline's.
    #[arg(long, default_value_t = 0.15)]
    allowed_slowdown: f64,
    /// How far the mean relative difference from the reference depth may
    /// exceed the baseline's.
    #[arg(long, default_value_t = 0.002)]
    allowed_difference: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    difference: Difference,
}

/// How far the measured depth is from the reference depth, over every pixel
/// of every timed frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

/// How far a report may be from its baseline.
#[derive(Debug, Clone, Copy)]
struct Limits {
    /// The share by which the median frame time may exceed the baseline's.
    slowdown: f64,
    /// How far the mean relative difference may exceed the baseline's.
    difference: f64,
}

/// One way in which a report is worse than its baseline.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
enum Regression {
    #[error(
        "the median frame takes {measured_ms:.1} ms, and the baseline's takes {baseline_ms:.1} ms"
    )]
    Slower { baseline_ms: f64, measured_ms: f64 },
    #[error(
        "the mean relative difference from the reference is {measured:.4}, and the baseline's is {baseline:.4}"
    )]
    LessAccurate { baseline: f64, measured: f64 },
    #[error("{measured:.4} of the depths are not finite, and {baseline:.4} of the baseline's are")]
    NotFinite { baseline: f64, measured: f64 },
}

/// The baseline was recorded with another provider, model or state memory,
/// so its numbers say nothing about this run.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("the baseline is for {baseline:?}, and this run measured {measured:?}")]
struct OtherConfiguration {
    baseline: (String, PathBuf, bool),
    measured: (String, PathBuf, bool),
}

/// Returns the ways in which `measured` is worse than `baseline` beyond
/// `limits`. Timings vary from run to run, so a frame time regresses only
/// past the allowed slowdown. A depth that is not finite is always a
/// regression unless the baseline had as many.
fn regressions(
    baseline: &Report,
    measured: &Report,
    limits: Limits,
) -> Result<Vec<Regression>, OtherConfiguration> {
    let configuration = |report: &Report| {
        (
            report.provider.clone(),
            report.model.clone(),
            report.host_state,
        )
    };
    if configuration(baseline) != configuration(measured) {
        return Err(OtherConfiguration {
            baseline: configuration(baseline),
            measured: configuration(measured),
        });
    }
    let slower = (measured.median_ms > baseline.median_ms * (1.0 + limits.slowdown)).then_some(
        Regression::Slower {
            baseline_ms: baseline.median_ms,
            measured_ms: measured.median_ms,
        },
    );
    let (before, after) = (&baseline.difference, &measured.difference);
    let less_accurate = (after.mean_relative > before.mean_relative + limits.difference).then_some(
        Regression::LessAccurate {
            baseline: before.mean_relative,
            measured: after.mean_relative,
        },
    );
    let not_finite = (after.non_finite > before.non_finite).then_some(Regression::NotFinite {
        baseline: before.non_finite,
        measured: after.non_finite,
    });
    Ok([slower, less_accurate, not_finite]
        .into_iter()
        .flatten()
        .collect())
}

#[derive(Debug, thiserror::Error)]
enum BenchmarkError {
    #[error(transparent)]
    OtherConfiguration(#[from] OtherConfiguration),
    #[error("this run is worse than its baseline: {}", .0.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "))]
    Regressed(Vec<Regression>),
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

    let Some(path) = &args.baseline else {
        return Ok(());
    };
    let baseline: Report = serde_json::from_slice(&std::fs::read(path)?)?;
    let limits = Limits {
        slowdown: args.allowed_slowdown,
        difference: args.allowed_difference,
    };
    let regressed = regressions(&baseline, &report, limits)?;
    if regressed.is_empty() {
        return Ok(());
    }
    Err(BenchmarkError::Regressed(regressed))
}

/// Decodes the first `count` frames of the video at the model's input size.
fn decode(args: &Args, count: usize) -> Result<Vec<VideoFrame>, BenchmarkError> {
    let (sender, receiver) = mpsc::channel();
    let playback = GstVideoPlayer.play(
        &std::path::absolute(&args.video)?,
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

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    fn report(median_ms: f64, mean_relative: f64, non_finite: f64) -> Report {
        Report {
            provider: "migraphx".into(),
            model: "s.onnx".into(),
            host_state: false,
            load_ms: 1_000.0,
            first_frame_ms: 60.0,
            median_ms,
            p95_ms: median_ms,
            worst_ms: median_ms,
            preprocess_ms: 1.0,
            inference_ms: median_ms - 1.0,
            difference: Difference {
                non_finite,
                mean_relative,
                worst_relative: 0.1,
                delta1: 1.0,
                within_one_percent: 0.9,
            },
        }
    }

    const LIMITS: Limits = Limits {
        slowdown: 0.15,
        difference: 0.002,
    };

    #[rstest]
    #[case::the_same(report(40.0, 0.003, 0.0), Vec::new())]
    #[case::within_the_allowed_slowdown(report(45.9, 0.003, 0.0), Vec::new())]
    #[case::faster_and_closer(report(30.0, 0.001, 0.0), Vec::new())]
    #[case::slower(
        report(46.1, 0.003, 0.0),
        vec![Regression::Slower { baseline_ms: 40.0, measured_ms: 46.1 }]
    )]
    #[case::less_accurate(
        report(40.0, 0.0051, 0.0),
        vec![Regression::LessAccurate { baseline: 0.003, measured: 0.0051 }]
    )]
    #[case::not_finite(
        report(40.0, 0.003, 0.25),
        vec![Regression::NotFinite { baseline: 0.0, measured: 0.25 }]
    )]
    #[case::slower_and_less_accurate(
        report(50.0, 0.01, 0.0),
        vec![
            Regression::Slower { baseline_ms: 40.0, measured_ms: 50.0 },
            Regression::LessAccurate { baseline: 0.003, measured: 0.01 },
        ]
    )]
    fn a_report_regresses_only_beyond_the_limits(
        #[case] measured: Report,
        #[case] expected: Vec<Regression>,
    ) {
        assert_eq!(
            regressions(&report(40.0, 0.003, 0.0), &measured, LIMITS),
            Ok(expected)
        );
    }

    #[test]
    fn a_baseline_of_another_configuration_is_refused() {
        let baseline = Report {
            provider: "cpu".into(),
            ..report(40.0, 0.003, 0.0)
        };

        assert_eq!(
            regressions(&baseline, &report(40.0, 0.003, 0.0), LIMITS),
            Err(OtherConfiguration {
                baseline: ("cpu".into(), "s.onnx".into(), false),
                measured: ("migraphx".into(), "s.onnx".into(), false),
            })
        );
    }
}
