// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Times the GPU preprocessing pass against the CPU path for camera-sized
//! NV12 frames and a 640x480 tensor. Run it with
//! `cargo run --release --example preprocess_timings -p dp2-gpu`.

#![expect(
    clippy::print_stdout,
    reason = "the example reports its timings on standard output"
)]

use std::time::{Duration, Instant};

use dp2_core::Dimensions;
use dp2_depth::frame_to_nchw_f32;
use dp2_gpu::{GpuContext, Nv12Frame, Preprocessor};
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
        let mut pass = Preprocessor::new(&context, input, target)?;
        let frame = Nv12Frame::new(input, &bytes)?;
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
    Ok(())
}
