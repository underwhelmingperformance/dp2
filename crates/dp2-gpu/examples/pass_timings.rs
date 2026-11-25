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

use std::time::{Duration, Instant};

use dp2_core::{
    DepthMap, DepthMapConfig, DepthMapEffect, Dimensions, FrameEffect, PixelFormat, VideoFrame,
};
use dp2_depth::frame_to_nchw_f32;
use dp2_gpu::{DepthMapPass, Frame, FrameLayout, GpuContext, Preprocessor};
use dp2_pipewire::{SpaVideoFormat, decode_spa_frame};

const WARM_UP: u32 = 10;
const RUNS: u32 = 100;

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
            let frame =
                decode_spa_frame(&bytes, width as usize, input, SpaVideoFormat::Nv12, 0, 0)?;
            std::hint::black_box(frame_to_nchw_f32(&frame, target));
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
    let mut pass = DepthMapPass::new(&context, target)?;
    let gpu = mean(|| {
        std::hint::black_box(pass.run(&values, &config)?);
        Ok(())
    })?;
    println!(
        "640x480 depth map effect: CPU {:.2} ms, GPU {:.2} ms",
        cpu.as_secs_f64() * 1000.0,
        gpu.as_secs_f64() * 1000.0
    );
    Ok(())
}
