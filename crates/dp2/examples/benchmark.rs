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
//! With `--child`, the model runs in a `dp2 infer` child process, as it does
//! in the daemon, and with `--host-depth` the depth comes back through host
//! memory where it would otherwise stay on the GPU.
//!
//! The frames are scaled to `--width` by `--height`, 1280x720 unless the
//! options say otherwise. The models get a grid of patches of that shape, as
//! the daemon gives them, unless `--exported-grid` keeps the grid of the
//! export.
//!
//! With `--baseline`, the program compares its report with a report that an
//! earlier run on the same machine printed, and fails if inference became
//! slower or less accurate than `--allowed-slowdown` and
//! `--allowed-difference` permit.

use std::{
    io::Write,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::mpsc,
    time::{Duration, Instant},
};

use clap::Parser;
use dp2::GpuArg;
use dp2_core::{DepthEstimator, DepthMap, Dimensions, VideoFrame};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, OnnxDepthPro2Estimator, StageTimings,
    StateMemory, TensorSession, load_onnx_runtime,
};
use dp2_gpu::LazyGpuContext;
use dp2_graph::Model;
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
    /// The dp2 executable, to run the measured model in a `dp2 infer` child
    /// process as the daemon does. Without it the model runs in this
    /// process.
    #[cfg(target_os = "linux")]
    #[arg(long)]
    child: Option<PathBuf>,
    /// Read the depth through host memory, to measure what leaving it on the
    /// GPU saves.
    #[arg(long)]
    host_depth: bool,
    /// Keep the grid of patches that the models were exported with, to
    /// measure what a grid of the frames' shape saves.
    #[arg(long)]
    exported_grid: bool,
    /// The width that the video's frames are scaled to, as a camera would
    /// deliver them.
    #[arg(long, default_value_t = 1280)]
    width: u32,
    /// The height that the video's frames are scaled to.
    #[arg(long, default_value_t = 720)]
    height: u32,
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
    /// Whether the model ran in a child process.
    #[serde(default)]
    child: bool,
    /// Whether the depth came back through host memory by request.
    #[serde(default)]
    host_depth: bool,
    /// The width and height of the model's input in pixels, which follow
    /// from its grid of patches. A report from before the grid was fitted
    /// lacks them, and every model then had the exported 640x480.
    #[serde(default = "exported_input")]
    model_input: (u32, u32),
    /// The share of the timed depth maps whose values stayed on the GPU.
    #[serde(default)]
    depth_on_device: f64,
    /// The median time to read a depth map's values in host memory after
    /// its estimate, which is a copy for a map on the GPU.
    #[serde(default)]
    depth_read_ms: f64,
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

const fn exported_input() -> (u32, u32) {
    (640, 480)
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

/// What a report measured.
#[derive(Debug, Clone, PartialEq)]
struct Configuration {
    provider: String,
    model: PathBuf,
    host_state: bool,
    child: bool,
    host_depth: bool,
    model_input: (u32, u32),
}

impl From<&Report> for Configuration {
    fn from(report: &Report) -> Self {
        Self {
            provider: report.provider.clone(),
            model: report.model.clone(),
            host_state: report.host_state,
            child: report.child,
            host_depth: report.host_depth,
            model_input: report.model_input,
        }
    }
}

/// The baseline was recorded with another configuration, so its numbers
/// cannot be compared with this run's.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("the baseline is for {baseline:?}, and this run measured {measured:?}")]
struct OtherConfiguration {
    baseline: Box<Configuration>,
    measured: Box<Configuration>,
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
    if Configuration::from(baseline) != Configuration::from(measured) {
        return Err(OtherConfiguration {
            baseline: Box::new(baseline.into()),
            measured: Box::new(measured.into()),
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
    Graph(#[from] dp2_graph::GraphError),
    #[cfg(target_os = "linux")]
    #[error(transparent)]
    Child(#[from] dp2_inference::InferenceError),
    #[error(transparent)]
    PipeWire(#[from] dp2_pipewire::PipeWireError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Dimensions(#[from] dp2_core::FrameError),
}

/// The path of `model` for a grid of patches of `frames`' shape: `rewritten`,
/// after the model has been rewritten into it, or `model` itself when it has
/// that grid already or dp2 cannot read a grid from it.
fn fitted(model: &Path, frames: Dimensions, rewritten: &Path) -> Result<PathBuf, BenchmarkError> {
    let graph = Model::load(model)?;
    let Ok(exported) = graph.patch_grid() else {
        return Ok(model.to_path_buf());
    };
    let grid = exported.fitted(frames.width(), frames.height());
    if grid == exported {
        return Ok(model.to_path_buf());
    }
    graph.to_patch_grid(grid)?.save(rewritten)?;
    Ok(rewritten.to_path_buf())
}

/// What the measured estimator did with the frames.
struct Timed {
    load_ms: f64,
    /// The time of each estimate, warm-up frames included.
    times: Vec<f64>,
    /// The stages of each timed estimate.
    stages: Vec<StageTimings>,
    /// The depth of each timed frame in metres.
    depths: Vec<Vec<f32>>,
    /// The number of timed depth maps whose values stayed on the GPU.
    on_device: usize,
    /// The time to read each timed depth map's values in host memory.
    reads: Vec<f64>,
    /// The size of the depth maps, which is the size of the model's input.
    model_input: Option<Dimensions>,
}

impl Timed {
    /// The report of this run, with the difference between its depths and
    /// `expected`, the reference depths of the timed frames.
    fn report(self, args: &Args, child: bool, warmup: usize, expected: &[DepthMap]) -> Report {
        let Self {
            load_ms,
            times,
            stages,
            depths,
            on_device,
            mut reads,
            model_input,
        } = self;
        let stage_median = |stage: fn(&StageTimings) -> Duration| {
            let mut sorted: Vec<f64> = stages
                .iter()
                .map(|timings| stage(timings).as_secs_f64() * 1_000.0)
                .collect();
            sorted.sort_by(f64::total_cmp);
            percentile(&sorted, 0.5)
        };
        reads.sort_by(f64::total_cmp);
        #[expect(
            clippy::cast_precision_loss,
            reason = "a benchmark has far fewer frames than f64 has integers"
        )]
        let depth_on_device = on_device as f64 / depths.len().max(1) as f64;
        let mut sorted = times.get(warmup..).unwrap_or_default().to_vec();
        sorted.sort_by(f64::total_cmp);
        Report {
            provider: args.provider.as_str().to_owned(),
            model: args.model.clone(),
            host_state: args.host_state,
            child,
            host_depth: args.host_depth,
            model_input: model_input.map_or((0, 0), |size| (size.width(), size.height())),
            depth_on_device,
            depth_read_ms: percentile(&reads, 0.5),
            load_ms,
            first_frame_ms: times.first().copied().unwrap_or_default(),
            median_ms: percentile(&sorted, 0.5),
            p95_ms: percentile(&sorted, 0.95),
            worst_ms: sorted.last().copied().unwrap_or_default(),
            preprocess_ms: stage_median(|timings| timings.preprocess),
            inference_ms: stage_median(|timings| timings.inference),
            difference: difference(
                depths.iter().flat_map(|depth| depth.iter().copied()),
                expected
                    .iter()
                    .flat_map(|depth| depth.values_meters().iter().copied()),
            ),
        }
    }
}

/// Loads the measured model in a child process when `args` asks for one,
/// and in this process otherwise, and runs it on `frames`. Returns whether
/// a child ran the model.
#[cfg(target_os = "linux")]
fn measure(
    args: &Args,
    config: &DepthPro2Config,
    frames: &[VideoFrame],
    warmup: usize,
) -> Result<(bool, Timed), BenchmarkError> {
    let Some(executable) = &args.child else {
        return Ok((false, in_process(args, config, frames, warmup)?));
    };
    // The child gives the model its grid, as it does for the daemon.
    let config = DepthPro2Config {
        gpu_address: LazyGpuContext::shared()
            .get()
            .and_then(|context| context.pci_address()),
        grid: if args.exported_grid {
            dp2_depth::ModelGrid::Exported
        } else {
            dp2_depth::ModelGrid::Fitted
        },
        frames: frames.first().map(VideoFrame::dimensions),
        model_path: args.model.clone(),
        ..config.clone()
    };
    let loading = Instant::now();
    let session = dp2_inference::RemoteSession::start(executable, &config)?;
    let estimator = OnnxDepthPro2Estimator::with_session(session, &config.focal_length);
    Ok((true, timed(args, estimator, loading, frames, warmup)?))
}

/// Only Linux has the inference child.
#[cfg(not(target_os = "linux"))]
fn measure(
    args: &Args,
    config: &DepthPro2Config,
    frames: &[VideoFrame],
    warmup: usize,
) -> Result<(bool, Timed), BenchmarkError> {
    Ok((false, in_process(args, config, frames, warmup)?))
}

/// Loads the measured model in this process and runs it on `frames`.
fn in_process(
    args: &Args,
    config: &DepthPro2Config,
    frames: &[VideoFrame],
    warmup: usize,
) -> Result<Timed, BenchmarkError> {
    let loading = Instant::now();
    let estimator = OnnxDepthPro2Estimator::from_config(config)?;
    timed(args, estimator, loading, frames, warmup)
}

/// Runs `estimator`, which began to load at `loading`, on `frames`, and
/// times every estimate. The first `warmup` frames only warm the model up.
fn timed<S: TensorSession>(
    args: &Args,
    estimator: OnnxDepthPro2Estimator<S>,
    loading: Instant,
    frames: &[VideoFrame],
    warmup: usize,
) -> Result<Timed, BenchmarkError> {
    let mut estimator = if args.host_depth {
        estimator.with_depth_in_host_memory()
    } else {
        estimator
    };
    let mut timed = Timed {
        load_ms: milliseconds(loading),
        times: Vec::with_capacity(frames.len()),
        stages: Vec::new(),
        depths: Vec::new(),
        on_device: 0,
        reads: Vec::new(),
        model_input: None,
    };
    for (index, frame) in frames.iter().enumerate() {
        let started = Instant::now();
        let depth = estimator.estimate(frame)?;
        timed.times.push(milliseconds(started));
        if index < warmup {
            continue;
        }
        timed.stages.extend(estimator.last_timings());
        timed.model_input = Some(depth.dimensions());
        timed.on_device += usize::from(depth.device().is_some());
        // The map is dropped after each frame, as the pipeline drops a map
        // when the next one arrives, so its buffer on the GPU is free again.
        let reading = Instant::now();
        let values = depth.values_meters().to_vec();
        timed.reads.push(milliseconds(reading));
        timed.depths.push(values);
    }
    Ok(timed)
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
    // A session in this process keeps a model's grid, so the benchmark
    // rewrites the models that it loads itself.
    let grids = tempfile::tempdir()?;
    let fit = |model: &PathBuf, name: &str| match frames.first() {
        Some(frame) if !args.exported_grid => {
            fitted(model, frame.dimensions(), &grids.path().join(name))
        }
        _ => Ok(model.clone()),
    };
    let measured = DepthPro2Config {
        state_memory: if args.host_state {
            StateMemory::Host
        } else {
            StateMemory::Device
        },
        ..config(&fit(&args.model, "measured.onnx")?, args.provider)
    };
    // ONNX Runtime must load before anything opens Vulkan, because the
    // Vulkan driver can bring an older libstdc++ into the process.
    load_onnx_runtime(&measured)?;

    let reference_model = args.reference_model.as_ref().unwrap_or(&args.model);
    let mut reference = OnnxDepthPro2Estimator::from_config(&config(
        &fit(reference_model, "reference.onnx")?,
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

    let (child, timed) = measure(&args, &measured, &frames, warmup)?;
    let report = timed.report(&args, child, warmup, &expected);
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
        Dimensions::new(args.width, args.height)?,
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
            child: false,
            host_depth: false,
            model_input: (640, 480),
            depth_on_device: 0.0,
            depth_read_ms: 0.0,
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

        let measured = Configuration {
            provider: "migraphx".into(),
            model: "s.onnx".into(),
            host_state: false,
            child: false,
            host_depth: false,
            model_input: (640, 480),
        };

        assert_eq!(
            regressions(&baseline, &report(40.0, 0.003, 0.0), LIMITS),
            Err(OtherConfiguration {
                baseline: Box::new(Configuration {
                    provider: "cpu".into(),
                    ..measured.clone()
                }),
                measured: Box::new(measured),
            })
        );
    }
}
