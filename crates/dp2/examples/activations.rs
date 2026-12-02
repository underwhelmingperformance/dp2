// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Runs a depth model on the CPU over frames from a video and reports, for
//! every output, the largest magnitude and how many values exceed the range
//! of half precision.
//!
//! Expose the intermediate tensors to report with `dp2-graph expose` first.
//! The frames come from the same GStreamer player that dp2 uses to import
//! videos.
//!
//! With `--provider-library` or `--reference-model`, the program compares
//! two runs instead, and reports each output whose values differ, in the
//! order of the model's outputs. The model runs on a GPU device that the
//! plugin offers, or on the CPU without a plugin. The reference model,
//! which defaults to the model, runs on the CPU. The first output in the
//! list comes from the earliest node that computes differently, provided
//! that the outputs were exposed in graph order.
//!
//! ```sh
//! cargo run --release -p dp2 --example activations -- \
//!     --video clip.webm --model exposed.onnx --ort-dylib libonnxruntime.so
//! ```

use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::mpsc,
};

use clap::Parser;
use dp2_core::{Dimensions, VideoFrame};
use dp2_pipewire::{GstVideoPlayer, PlaybackEvent, VideoPlayer};
use half::f16;
use ndarray::{Array1, Array4};
use ort::{
    AsPointer,
    environment::Environment,
    memory::DeviceType,
    session::{
        Session, SessionInputValue, SessionOutputs,
        builder::{GraphOptimizationLevel, SessionBuilder},
    },
    value::{DynValue, Tensor},
};
use tracing::info;

/// The largest finite value of an IEEE half-precision float.
const HALF_MAX: f32 = 65504.0;

#[derive(Debug, Parser)]
struct Args {
    /// The video file to take frames from.
    #[arg(long)]
    video: PathBuf,
    /// The model, with the tensors to report exposed as outputs.
    #[arg(long)]
    model: PathBuf,
    /// The ONNX Runtime library to load.
    #[arg(long)]
    ort_dylib: PathBuf,
    /// The number of frames to run.
    #[arg(long, default_value_t = 3)]
    frames: usize,
    /// The focal length in pixels to pass as `f_px`.
    #[arg(long, default_value_t = 554.256)]
    focal_length: f32,
    /// An execution provider plugin whose GPU device runs the model.
    #[arg(long)]
    provider_library: Option<PathBuf>,
    /// Which of the plugin's GPU devices runs the model, by its position in
    /// the list that the program prints. A plugin with one GPU device needs
    /// no choice.
    #[arg(long)]
    device: Option<usize>,
    /// The model that the CPU runs for the reference values. Outputs of the
    /// two models with the same name are compared.
    #[arg(long)]
    reference_model: Option<PathBuf>,
    /// The graph optimisations that ONNX Runtime applies to the model's
    /// session when it is compared. The reference session always uses
    /// ONNX Runtime's default.
    #[arg(long, value_enum, default_value_t = Optimization::All)]
    optimization: Optimization,
    /// The relative difference beyond which an output counts as different:
    /// the largest absolute difference divided by the CPU output's largest
    /// magnitude.
    #[arg(long, default_value_t = 0.01)]
    tolerance: f32,
}

/// ONNX Runtime's graph optimisation levels.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum Optimization {
    Disable,
    Basic,
    Extended,
    Layout,
    All,
}

impl From<Optimization> for GraphOptimizationLevel {
    fn from(optimization: Optimization) -> Self {
        match optimization {
            Optimization::Disable => Self::Disable,
            Optimization::Basic => Self::Level1,
            Optimization::Extended => Self::Level2,
            Optimization::Layout => Self::Level3,
            Optimization::All => Self::All,
        }
    }
}

/// How far one output of the model is from the reference's, over every
/// frame. The magnitudes cover only values that are finite in both runs.
#[derive(Debug, Default)]
struct Divergence {
    largest: f32,
    largest_difference: f32,
    non_finite_measured: u64,
    non_finite_expected: u64,
}

impl Divergence {
    fn relative(&self) -> f32 {
        self.largest_difference / self.largest.max(f32::MIN_POSITIVE)
    }
}

/// What one output contained over every frame.
#[derive(Debug, Default)]
struct Range {
    largest: f32,
    beyond_half: u64,
    non_finite: u64,
    values: u64,
}

#[derive(Debug, thiserror::Error)]
enum ActivationsError {
    #[error("the video ended after {0} frames")]
    VideoEnded(usize),
    #[error("the plugin offers no GPU device")]
    NoPluginDevice,
    #[error("the plugin offers {0} GPU devices, so choose one with --device")]
    AmbiguousDevice(usize),
    #[error("the plugin offers {available} GPU devices, so there is no device {chosen}")]
    UnknownDevice { chosen: usize, available: usize },
    #[error(transparent)]
    Ort(#[from] ort::Error),
    #[error(transparent)]
    OrtLibrary(#[from] ort::LoadDynamicError),
    #[error(transparent)]
    PipeWire(#[from] dp2_pipewire::PipeWireError),
    #[error(transparent)]
    Frame(#[from] dp2_core::FrameError),
    #[error(transparent)]
    Shape(#[from] ndarray::ShapeError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl From<ort::Error<ort::session::builder::SessionBuilder>> for ActivationsError {
    fn from(err: ort::Error<ort::session::builder::SessionBuilder>) -> Self {
        Self::Ort(err.into())
    }
}

fn main() -> Result<(), ActivationsError> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("DP2_LOG")
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    let dimensions = Dimensions::new(640, 480)?;

    let (sender, receiver) = mpsc::channel();
    let playback = GstVideoPlayer.play(
        &std::path::absolute(&args.video)?,
        dimensions,
        Box::new(move |event| {
            let _ = sender.send(event);
        }),
    )?;
    let mut frames = Vec::with_capacity(args.frames);
    while frames.len() < args.frames {
        match receiver.recv() {
            Ok(PlaybackEvent::Frame(frame)) => frames.push(frame),
            Ok(PlaybackEvent::Ended) | Err(_) => {
                return Err(ActivationsError::VideoEnded(frames.len()));
            }
        }
    }
    drop(playback);

    let environment = ort::init_from(&args.ort_dylib)?
        .with_name("dp2-activations")
        .with_telemetry(false)
        .build()?;
    if args.provider_library.is_some() || args.reference_model.is_some() {
        return compare(&args, &environment, &frames);
    }
    let mut session = Session::builder(&environment)?.commit_from_file(&args.model)?;

    let mut ranges: BTreeMap<String, Range> = BTreeMap::new();
    for frame in &frames {
        let outputs = session.run(inputs(frame, args.focal_length)?)?;
        for (name, value) in &outputs {
            let Some(values) = values(&value) else {
                continue;
            };
            let range = ranges.entry(name.to_owned()).or_default();
            for &x in &values {
                range.values += 1;
                if !x.is_finite() {
                    range.non_finite += 1;
                    continue;
                }
                range.largest = range.largest.max(x.abs());
                range.beyond_half += u64::from(x.abs() > HALF_MAX);
            }
        }
    }

    let mut sorted: Vec<_> = ranges.into_iter().collect();
    sorted.sort_by(|a, b| b.1.largest.total_cmp(&a.1.largest));
    let mut stdout = std::io::stdout().lock();
    for (name, range) in sorted {
        writeln!(
            stdout,
            "{name}\tlargest {:.1}\tbeyond half precision {} of {}\tnon-finite {}",
            range.largest, range.beyond_half, range.values, range.non_finite
        )?;
    }
    Ok(())
}

/// The model's inputs for `frame`: its pixels scaled to [0, 1] and the focal
/// length in pixels.
fn inputs(
    frame: &VideoFrame,
    focal_length: f32,
) -> Result<Vec<(String, SessionInputValue<'static>)>, ActivationsError> {
    let rgb = frame.to_rgb8()?;
    let pixels = Array4::from_shape_fn((1, 3, 480, 640), |(_, channel, y, x)| {
        f32::from(rgb[(y * 640 + x) * 3 + channel]) / 255.0
    });
    Ok(vec![
        (
            "pixel_values".to_owned(),
            SessionInputValue::from(Tensor::from_array(pixels)?),
        ),
        (
            "f_px".to_owned(),
            SessionInputValue::from(Tensor::from_array(Array1::from_vec(vec![focal_length]))?),
        ),
    ])
}

/// The values of a single- or half-precision output as `f32`, or `None` for
/// any other element type.
fn values(value: &DynValue) -> Option<Vec<f32>> {
    if let Ok(values) = value.try_extract_array::<f32>() {
        return Some(values.iter().copied().collect());
    }
    let values = value.try_extract_array::<f16>().ok()?;
    Some(values.iter().map(|x| x.to_f32()).collect())
}

/// Runs the model on the plugin's first GPU device, or on the CPU, and the
/// reference model on the CPU, and prints each output that differs, in the
/// order of the model's outputs.
fn compare(
    args: &Args,
    environment: &Environment,
    frames: &[VideoFrame],
) -> Result<(), ActivationsError> {
    let mut builder =
        Session::builder(environment)?.with_optimization_level(args.optimization.into())?;
    if let Some(library) = &args.provider_library {
        builder = with_plugin_gpu(builder, environment, library, args.device)?;
    }
    let mut measured_session = builder.commit_from_file(&args.model)?;
    let reference_model = args.reference_model.as_ref().unwrap_or(&args.model);
    let mut reference_session = Session::builder(environment)?.commit_from_file(reference_model)?;

    let names: Vec<String> = measured_session
        .outputs()
        .iter()
        .map(|output| output.name().to_owned())
        .collect();
    let mut divergences: BTreeMap<String, Divergence> = BTreeMap::new();
    for frame in frames {
        let measured = measured_session.run(inputs(frame, args.focal_length)?)?;
        let expected = reference_session.run(inputs(frame, args.focal_length)?)?;
        record(&expected, &measured, &mut divergences);
    }

    let mut stdout = std::io::stdout().lock();
    for name in &names {
        let Some(divergence) = divergences.get(name) else {
            continue;
        };
        if divergence.non_finite_measured == 0
            && divergence.non_finite_expected == 0
            && divergence.relative() <= args.tolerance
        {
            continue;
        }
        writeln!(
            stdout,
            "{name}\trelative {:.4}\tlargest {:.3}\tlargest difference {:.3}\tnon-finite {} \
             (reference {})",
            divergence.relative(),
            divergence.largest,
            divergence.largest_difference,
            divergence.non_finite_measured,
            divergence.non_finite_expected
        )?;
    }
    Ok(())
}

/// Registers the plugin `library` and adds one of its GPU devices to
/// `builder`: the one that `--device` chooses, or its only one. The plugin's
/// devices are those that appear when it registers.
fn with_plugin_gpu(
    builder: SessionBuilder,
    environment: &Environment,
    library: &Path,
    chosen: Option<usize>,
) -> Result<SessionBuilder, ActivationsError> {
    let existing: Vec<_> = environment.devices().map(|device| device.ptr()).collect();
    environment.register_ep_library("plugin", library)?;
    let gpus: Vec<_> = environment
        .devices()
        .filter(|device| !existing.contains(&device.ptr()))
        .filter(|device| device.hardware_device().ty() == DeviceType::GPU)
        .collect();
    for (index, device) in gpus.iter().enumerate() {
        let hardware = device.hardware_device();
        info!(
            index,
            execution_provider = device.ep().unwrap_or_default(),
            vendor = hardware.vendor().unwrap_or_default(),
            device = hardware.id(),
            "the plugin offers a GPU device"
        );
    }
    let index = match (chosen, gpus.len()) {
        (_, 0) => return Err(ActivationsError::NoPluginDevice),
        (None, 1) => 0,
        (None, available) => return Err(ActivationsError::AmbiguousDevice(available)),
        (Some(chosen), available) if chosen >= available => {
            return Err(ActivationsError::UnknownDevice { chosen, available });
        }
        (Some(chosen), _) => chosen,
    };
    let device = gpus
        .into_iter()
        .nth(index)
        .ok_or(ActivationsError::NoPluginDevice)?;
    Ok(builder.with_devices([device], None)?)
}

/// Adds the differences between each output of the reference, `expected`,
/// and of the model, `measured`, to `divergences`.
fn record(
    expected: &SessionOutputs<'_>,
    measured: &SessionOutputs<'_>,
    divergences: &mut BTreeMap<String, Divergence>,
) {
    for (name, value) in expected {
        let (Some(expected), Some(measured)) =
            (values(&value), measured.get(name).and_then(values))
        else {
            continue;
        };
        let divergence = divergences.entry(name.to_owned()).or_default();
        for (expected, measured) in expected.into_iter().zip(measured) {
            divergence.non_finite_measured += u64::from(!measured.is_finite());
            divergence.non_finite_expected += u64::from(!expected.is_finite());
            if !measured.is_finite() || !expected.is_finite() {
                continue;
            }
            divergence.largest = divergence.largest.max(expected.abs());
            divergence.largest_difference = divergence
                .largest_difference
                .max((measured - expected).abs());
        }
    }
}
