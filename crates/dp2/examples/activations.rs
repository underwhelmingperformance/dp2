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
//! ```sh
//! cargo run --release -p dp2 --example activations -- \
//!     --video clip.webm --model exposed.onnx --ort-dylib libonnxruntime.so
//! ```

use std::{collections::BTreeMap, io::Write, path::PathBuf, sync::mpsc};

use clap::Parser;
use dp2_core::Dimensions;
use dp2_pipewire::{GstVideoPlayer, PlaybackEvent, VideoPlayer};
use ndarray::{Array1, Array4};
use ort::{
    session::{Session, SessionInputValue},
    value::Tensor,
};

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

fn main() -> Result<(), ActivationsError> {
    let args = Args::parse();
    let dimensions = Dimensions::new(640, 480)?;

    let (sender, receiver) = mpsc::channel();
    let playback = GstVideoPlayer.play(
        &args.video,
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
    let mut session = Session::builder(&environment)?.commit_from_file(&args.model)?;

    let mut ranges: BTreeMap<String, Range> = BTreeMap::new();
    for frame in &frames {
        let rgb = frame.to_rgb8()?;
        let pixels = Array4::from_shape_fn((1, 3, 480, 640), |(_, channel, y, x)| {
            f32::from(rgb[(y * 640 + x) * 3 + channel]) / 255.0
        });
        let inputs: Vec<(String, SessionInputValue<'_>)> = vec![
            (
                "pixel_values".to_owned(),
                SessionInputValue::from(Tensor::from_array(pixels)?),
            ),
            (
                "f_px".to_owned(),
                SessionInputValue::from(Tensor::from_array(Array1::from_vec(vec![
                    args.focal_length,
                ]))?),
            ),
        ];
        let outputs = session.run(inputs)?;
        for (name, value) in &outputs {
            let Ok(values) = value.try_extract_array::<f32>() else {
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
