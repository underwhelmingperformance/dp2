// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Times the GPU passes against the CPU code that they replace: the
//! preprocessing of camera-sized NV12 frames into a 640x480 tensor, and the
//! depth-map effect on a 640x480 depth map. Run it with
//! `cargo run --release --example pass_timings -p dp2-gpu`.

#![expect(
    clippy::print_stdout,
    reason = "the example reports its timings on standard output"
)]

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use dp2_core::{
    BackgroundBlurConfig, CaptureFormat, CapturedFrame, CpuImporter, DepthMap, DepthMapConfig,
    DepthMapEffect, Dimensions, FrameEffect, FrameImporter, PixelFormat, PreviewWidth, VideoFrame,
    downsample_preview,
};
use dp2_depth::frame_to_nchw_f32;
use dp2_gpu::{
    BackgroundBlurPass, DepthInput, DepthMapPass, Frame, FrameLayout, GpuContext, Preprocessor,
    SubjectDepthPass,
};

const WARM_UP: u32 = 10;
const RUNS: u32 = 100;
/// The time between frames from a camera at 30 frames per second.
const FRAME_INTERVAL: Duration = Duration::from_millis(33);

fn mean(
    mut run: impl FnMut() -> Result<(), Box<dyn std::error::Error>>,
) -> Result<Duration, Box<dyn std::error::Error>> {
    for _ in 0..WARM_UP {
        run()?;
    }
    let start = Instant::now();
    for _ in 0..RUNS {
        run()?;
    }
    Ok(start.elapsed() / RUNS)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let context = GpuContext::new()?;
    println!("device: {}", context.device_name());
    let target = Dimensions::new(640, 480)?;
    for (width, height) in [(1280, 720), (1920, 1080)] {
        let input = Dimensions::new(width, height)?;
        let len = (width * height + width.div_ceil(2) * height.div_ceil(2) * 2) as usize;
        let bytes: Vec<u8> = (0..=250).cycle().take(len).collect();

        let cpu = mean(|| {
            let captured =
                CapturedFrame::new(input, CaptureFormat::Nv12, &bytes, width as usize, 0, 0);
            let frame = CpuImporter.import(&captured)?;
            std::hint::black_box(frame_to_nchw_f32(&frame, target)?);
            Ok(())
        })?;
        let mut pass = Preprocessor::new(&context, FrameLayout::Nv12, input, target)?;
        let frame = Frame::new(FrameLayout::Nv12, input, &bytes)?;
        let gpu = mean(|| {
            std::hint::black_box(pass.run(&frame)?);
            Ok(())
        })?;
        println!(
            "{width}x{height} NV12 to a 640x480 tensor: CPU {:.2} ms, GPU {:.2} ms",
            cpu.as_secs_f64() * 1000.0,
            gpu.as_secs_f64() * 1000.0
        );
    }

    let config = DepthMapConfig::default();
    let values: Vec<f32> = (0..target.pixel_count())
        .map(|index| 0.5 + f32::from(u8::try_from(index % 200).unwrap_or(0)) / 20.0)
        .collect();
    let frame = VideoFrame::packed(
        target,
        PixelFormat::Rgba8,
        0,
        0,
        vec![0; target.pixel_count() * 4],
    )?;
    let depth = DepthMap::new(target, values.clone(), 500.0)?;
    let effect = DepthMapEffect::new(&config);
    let cpu = mean(|| {
        std::hint::black_box(effect.apply(&frame, Some(&depth))?);
        Ok(())
    })?;
    let mut pass = DepthMapPass::new(&context, FrameLayout::Rgba8, target)?;
    let gpu = mean(|| {
        std::hint::black_box(pass.run(&values, &config)?);
        Ok(())
    })?;
    println!(
        "640x480 depth map effect: CPU {:.2} ms, GPU {:.2} ms",
        cpu.as_secs_f64() * 1000.0,
        gpu.as_secs_f64() * 1000.0
    );

    let input = Dimensions::new(1280, 720)?;
    let depths: Vec<f32> = (0..input.pixel_count())
        .map(|index| 0.5 + f32::from(u8::try_from(index % 200).unwrap_or(0)) / 20.0)
        .collect();
    let mut subject = SubjectDepthPass::new(&context, input)?;
    let gpu = mean(|| {
        std::hint::black_box(subject.run(&depths)?);
        Ok(())
    })?;
    println!(
        "1280x720 subject depths: GPU {:.2} ms",
        gpu.as_secs_f64() * 1000.0
    );

    time_background_blur(&context, input, &depths)
}

/// Times the background blur on a frame of `input` with `depths`, in total
/// and on the frame thread.
fn time_background_blur(
    context: &Arc<GpuContext>,
    input: Dimensions,
    depths: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let rgba: Vec<u8> = (0..=250).cycle().take(input.pixel_count() * 4).collect();
    let frame = Frame::new(FrameLayout::Rgba8, input, &rgba)?;
    let config = BackgroundBlurConfig::default();
    let mut blur = BackgroundBlurPass::new(context, FrameLayout::Rgba8, input)?;
    let gpu = mean(|| {
        // The sink downloads the output, which reads it.
        std::hint::black_box(blur.run(frame, depths, &config)?.bytes()?.to_vec());
        Ok(())
    })?;
    let convert = mean(|| {
        let bytes: Vec<u8> = depths
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        std::hint::black_box(bytes);
        Ok(())
    })?;
    println!(
        "1280x720 background blur: GPU {:.2} ms, of which converting the depth map to bytes {:.2} ms",
        gpu.as_secs_f64() * 1000.0,
        convert.as_secs_f64() * 1000.0
    );

    // A depth map usually lasts several frames, because depth estimation is
    // slower than the camera.
    let depth_map = DepthMap::new(input, depths.to_vec(), 500.0)?;
    for (label, depth) in [
        ("new depth values each frame", DepthInput::from(depths)),
        (
            "the same depth map each frame",
            DepthInput::from(&depth_map),
        ),
    ] {
        let mut submit = Duration::ZERO;
        for _ in 0..RUNS {
            thread::sleep(FRAME_INTERVAL);
            let start = Instant::now();
            std::hint::black_box(blur.run(frame, depth, &config)?);
            submit += start.elapsed();
        }
        println!(
            "1280x720 background blur on the frame thread, one frame every {} ms, {label}: {:.2} ms",
            FRAME_INTERVAL.as_millis(),
            (submit / RUNS).as_secs_f64() * 1000.0
        );
    }

    // A VideoFrame downloads a device frame's pixels once and reuses them.
    // Each run therefore wraps the GPU frame in a new VideoFrame, so every
    // run downloads the pixels, as the preview of each new output frame does.
    let output = Arc::new(blur.run(frame, &depth_map, &config)?);
    for width in [288, 640] {
        let preview = mean(|| {
            let fresh = VideoFrame::on_device(Arc::clone(&output) as _, 0, 0);
            std::hint::black_box(downsample_preview(&fresh, PreviewWidth::clamped(width))?);
            Ok(())
        })?;
        println!(
            "preview {width} pixels wide of a 1280x720 GPU frame: {:.2} ms",
            preview.as_secs_f64() * 1000.0
        );
    }
    Ok(())
}
