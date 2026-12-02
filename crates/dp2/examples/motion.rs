// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Measures what motion compensation gains on a video, as
//! `docs/motion-compensated-depth.md` describes.
//!
//! The program runs the depth model on every frame on the CPU, so each frame
//! has a depth map of its own. For a model that finishes one map every
//! `period` frames, it then compares two maps with each frame's own map: the
//! stale map that the pipeline would use for the frame, and that map moved
//! by the motion between the two frames. It prints one JSON object for each
//! period, with the mean relative difference over every pixel and over the
//! pixels near a depth edge, which is where the effects cut.
//!
//! ```sh
//! cargo run --release -p dp2 --example motion -- \
//!     --video clip.webm --model depthpro2-s.onnx --period 2 --period 6
//! ```

use std::{io::Write, num::NonZeroUsize, path::PathBuf, sync::mpsc, time::Instant};

use clap::Parser;
use dp2_core::{DepthEstimator, DepthMap, Dimensions, LumaPyramid, MotionField, VideoFrame};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, OnnxDepthPro2Estimator, load_onnx_runtime,
};
use dp2_gpu::{GpuPolicy, LazyGpuContext};
use dp2_pipewire::{GstVideoPlayer, PlaybackEvent, VideoPlayer};
use serde::Serialize;

/// The ratio between neighbouring depths beyond which a pixel is at a depth
/// edge.
const EDGE_RATIO: f32 = 1.1;

/// How far from a depth edge, in pixels of the depth map, a pixel still
/// counts as near it.
const EDGE_BAND: usize = 8;

#[derive(Debug, Parser)]
struct Args {
    /// The video file to take frames from.
    #[arg(long)]
    video: PathBuf,
    /// The depth model, which runs on the CPU.
    #[arg(long)]
    model: PathBuf,
    /// The ONNX Runtime library to load.
    #[arg(long)]
    ort_dylib: Option<PathBuf>,
    /// The number of frames to read.
    #[arg(long, default_value_t = 60)]
    frames: usize,
    /// How many frames pass between two depth maps. Give it once for each
    /// model rate to evaluate.
    #[arg(long, required = true)]
    period: Vec<NonZeroUsize>,
}

/// The mean relative difference from each frame's own depth map.
#[derive(Debug, Default, Serialize)]
struct Difference {
    /// Over every pixel.
    overall: f64,
    /// Over the pixels within [`EDGE_BAND`] of a depth edge.
    near_edges: f64,
}

#[derive(Debug, Serialize)]
struct Report {
    period: usize,
    /// The number of frames compared.
    frames: usize,
    /// The share of the compared pixels that are near a depth edge.
    edge_share: f64,
    stale: Difference,
    compensated: Difference,
    /// The median time to estimate the motion of one frame and move the
    /// depth map, on one CPU thread.
    compensation_ms: f64,
}

#[derive(Debug, thiserror::Error)]
enum MotionError {
    #[error("the video ended after {0} frames")]
    VideoEnded(usize),
    #[error("frames {0} and {1} have different sizes")]
    SizeChanged(usize, usize),
    #[error(transparent)]
    Depth(#[from] dp2_core::DepthError),
    #[error(transparent)]
    PipeWire(#[from] dp2_pipewire::PipeWireError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Frame(#[from] dp2_core::FrameError),
}

/// Sums of relative differences over all pixels and over the pixels near an
/// edge.
#[derive(Debug, Default)]
struct Totals {
    overall: f64,
    near_edges: f64,
}

impl Totals {
    fn add(&mut self, map: &DepthMap, own: &DepthMap, near_edge: &[bool]) {
        let values = map.values_meters().iter().zip(own.values_meters());
        for ((value, expected), near) in values.zip(near_edge) {
            let relative = f64::from((value - expected).abs() / expected.abs().max(1e-6));
            self.overall += relative;
            if *near {
                self.near_edges += relative;
            }
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel counts are far below f64's exact range"
    )]
    fn mean(&self, pixels: usize, edge_pixels: usize) -> Difference {
        Difference {
            overall: self.overall / pixels.max(1) as f64,
            near_edges: self.near_edges / edge_pixels.max(1) as f64,
        }
    }
}

fn main() -> Result<(), MotionError> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_env("DP2_LOG"))
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    LazyGpuContext::set_shared_policy(GpuPolicy::Off);

    let frames = decode(&args)?;
    let config = DepthPro2Config {
        ort_dylib_path: args.ort_dylib.clone(),
        execution_provider: ExecutionProviderPreference::Cpu,
        ..DepthPro2Config::new(&args.model)
    };
    load_onnx_runtime(&config)?;
    let mut estimator = OnnxDepthPro2Estimator::from_config(&config)?;
    let own: Vec<DepthMap> = frames
        .iter()
        .map(|frame| estimator.estimate(frame))
        .collect::<Result<_, _>>()?;
    drop(estimator);
    let pyramids: Vec<LumaPyramid> = frames
        .iter()
        .map(LumaPyramid::new)
        .collect::<Result<_, _>>()?;
    let edges: Vec<Vec<bool>> = own.iter().map(near_edges).collect();

    let mut stdout = std::io::stdout().lock();
    for period in args.period.iter().map(|period| period.get()) {
        let mut stale = Totals::default();
        let mut compensated = Totals::default();
        let mut times = Vec::new();
        let (mut compared, mut pixels, mut edge_pixels) = (0, 0, 0);
        for current in period..frames.len() {
            // The map for frame `reference` finishes one period later and is
            // in use until the next map finishes.
            let reference = (current / period - 1) * period;
            let started = Instant::now();
            let pyramid = LumaPyramid::new(&frames[current])?;
            let field = MotionField::between(&pyramid, &pyramids[reference])
                .ok_or(MotionError::SizeChanged(reference, current))?;
            let moved = field.warp(&own[reference]);
            times.push(started.elapsed().as_secs_f64() * 1000.0);

            stale.add(&own[reference], &own[current], &edges[current]);
            compensated.add(&moved, &own[current], &edges[current]);
            compared += 1;
            pixels += own[current].values_meters().len();
            edge_pixels += edges[current].iter().filter(|near| **near).count();
        }
        times.sort_by(f64::total_cmp);
        #[expect(
            clippy::cast_precision_loss,
            reason = "pixel counts are far below f64's exact range"
        )]
        let report = Report {
            period,
            frames: compared,
            edge_share: edge_pixels as f64 / pixels.max(1) as f64,
            stale: stale.mean(pixels, edge_pixels),
            compensated: compensated.mean(pixels, edge_pixels),
            compensation_ms: times.get(times.len() / 2).copied().unwrap_or_default(),
        };
        serde_json::to_writer(&mut stdout, &report)?;
        writeln!(stdout)?;
    }
    Ok(())
}

/// Decodes the first frames of the video at the model's input size.
fn decode(args: &Args) -> Result<Vec<VideoFrame>, MotionError> {
    let (sender, receiver) = mpsc::channel();
    let playback = GstVideoPlayer.play(
        &std::path::absolute(&args.video)?,
        Dimensions::new(640, 480)?,
        Box::new(move |event| {
            let _ = sender.send(event);
        }),
    )?;
    let mut frames = Vec::with_capacity(args.frames);
    while frames.len() < args.frames {
        match receiver.recv() {
            Ok(PlaybackEvent::Frame(frame)) => frames.push(frame),
            Ok(PlaybackEvent::Ended) | Err(_) => {
                return Err(MotionError::VideoEnded(frames.len()));
            }
        }
    }
    drop(playback);
    Ok(frames)
}

/// For each pixel of `map`, whether it is within [`EDGE_BAND`] pixels of a
/// place where the depth of two neighbouring pixels differs by more than
/// [`EDGE_RATIO`].
fn near_edges(map: &DepthMap) -> Vec<bool> {
    let width = map.dimensions().width() as usize;
    let height = map.dimensions().height() as usize;
    let depth = map.values_meters();
    let differs = |a: f32, b: f32| a.max(b) > a.min(b) * EDGE_RATIO;

    let mut edge = vec![false; depth.len()];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let across = x + 1 < width && differs(depth[index], depth[index + 1]);
            let down = y + 1 < height && differs(depth[index], depth[index + width]);
            edge[index] = across || down;
        }
    }

    // Widen the edges along the rows, then along the columns.
    let mut rows = vec![false; depth.len()];
    for y in 0..height {
        for x in 0..width {
            let from = x.saturating_sub(EDGE_BAND);
            let to = (x + EDGE_BAND).min(width - 1);
            rows[y * width + x] = edge[y * width + from..=y * width + to].contains(&true);
        }
    }
    let mut near = vec![false; depth.len()];
    for y in 0..height {
        let from = y.saturating_sub(EDGE_BAND);
        let to = (y + EDGE_BAND).min(height - 1);
        for x in 0..width {
            near[y * width + x] = (from..=to).any(|row| rows[row * width + x]);
        }
    }
    near
}
