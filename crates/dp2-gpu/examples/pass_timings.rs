// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Times the GPU passes against the CPU code that they replace: the
//! preprocessing of camera-sized NV12 frames into a 640x480 tensor, the
//! depth-map effect on a 640x480 depth map, the background blur, previews and
//! the import of Motion JPEG frames. Run it with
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
    BackgroundBlurPass, DepthInput, DepthMapPass, Frame, FrameLayout, GpuContext, GpuImporter,
    GpuPolicy, LazyGpuContext, Preprocessor, SubjectDepthPass,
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

    time_background_blur(&context, input, &depths)?;
    time_mjpeg_imports()
}

/// An importer and its name in the report.
type NamedImporter = (&'static str, Box<dyn FrameImporter>);

/// Times importing Motion JPEG frames of camera sizes on the CPU, on the GPU
/// importer, which decodes them on the CPU and uploads the result, and on
/// Linux on the GPU importer with the VA-API decoder.
fn time_mjpeg_imports() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Hardware)));
    let importers: Vec<NamedImporter> = vec![
        ("CPU", Box::new(CpuImporter)),
        ("GPU, decoded on the CPU", Box::new(gpu)),
        #[cfg(target_os = "linux")]
        vaapi_importer()?,
    ];
    for (width, height) in [(1280_u16, 720_u16), (1920, 1080)] {
        let dimensions = Dimensions::new(u32::from(width), u32::from(height))?;
        let jpeg = camera_like_jpeg(width, height)?;
        let captured = CapturedFrame::new(dimensions, CaptureFormat::Mjpeg, &jpeg, 0, 0, 0);
        for (name, importer) in &importers {
            let (wall, cpu) = mean_and_cpu(|| {
                std::hint::black_box(importer.import(&captured)?);
                Ok(())
            })?;
            let cpu = cpu.map_or_else(String::new, |cpu| {
                format!(
                    ", {:.2} ms of the process's CPU time",
                    cpu.as_secs_f64() * 1000.0
                )
            });
            println!(
                "{width}x{height} Motion JPEG of {} KiB, {name}: {:.2} ms{cpu}",
                jpeg.len() / 1024,
                wall.as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

/// The GPU importer with the VA-API decoder, on Linux.
#[cfg(target_os = "linux")]
fn vaapi_importer() -> Result<NamedImporter, dp2_vaapi::VaapiError> {
    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Hardware)))
        .with_jpeg_decoder(Arc::new(dp2_vaapi::VaapiJpegDecoder::new()?));
    Ok(("GPU, decoded with VA-API", Box::new(importer)))
}

/// Runs `run` as [`mean`] does, and returns the mean wall time and, where
/// the kernel reports it, the mean CPU time of the whole process. The VA-API
/// decoder and the drivers do some of the work on threads of their own.
fn mean_and_cpu(
    mut run: impl FnMut() -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(Duration, Option<Duration>), Box<dyn std::error::Error>> {
    for _ in 0..WARM_UP {
        run()?;
    }
    let cpu_start = process_cpu();
    let start = Instant::now();
    for _ in 0..RUNS {
        run()?;
    }
    let wall = start.elapsed() / RUNS;
    let cpu = cpu_start
        .zip(process_cpu())
        .map(|(start, end)| end.saturating_sub(start) / RUNS);
    Ok((wall, cpu))
}

/// The CPU time of the process's threads so far. Linux reports each
/// thread's time in nanoseconds as the first field of its `schedstat` file.
fn process_cpu() -> Option<Duration> {
    let mut nanoseconds: u64 = 0;
    for task in std::fs::read_dir("/proc/self/task").ok()? {
        let schedstat = std::fs::read_to_string(task.ok()?.path().join("schedstat")).ok()?;
        nanoseconds += schedstat.split_whitespace().next()?.parse::<u64>().ok()?;
    }
    Some(Duration::from_nanos(nanoseconds))
}

/// A 4:2:2 JPEG at quality 90 with smooth gradients and a little noise, which
/// compresses roughly as a camera's frames do.
fn camera_like_jpeg(width: u16, height: u16) -> Result<Vec<u8>, jpeg_encoder::EncodingError> {
    let mut state: u32 = 0x2545_f491;
    let mut rgb = Vec::with_capacity(usize::from(width) * usize::from(height) * 3);
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = state.to_be_bytes()[0] / 16;
            let horizontal = u8::try_from(u32::from(x) * 200 / u32::from(width)).unwrap_or(0);
            let vertical = u8::try_from(u32::from(y) * 200 / u32::from(height)).unwrap_or(0);
            rgb.extend_from_slice(&[
                horizontal.saturating_add(noise),
                vertical.saturating_add(noise),
                (horizontal / 2 + vertical / 2).saturating_add(noise),
            ]);
        }
    }
    let mut jpeg = Vec::new();
    let mut encoder = jpeg_encoder::Encoder::new(&mut jpeg, 90);
    encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_2);
    encoder.encode(&rgb, width, height, jpeg_encoder::ColorType::Rgb)?;
    Ok(jpeg)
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

    // An estimator returns a depth map at its model's size. The pass resizes
    // it, and with motion compensation it first moves it to each frame.
    let model_size = Dimensions::new(640, 480)?;
    let model_map = DepthMap::new(
        model_size,
        depths[..model_size.pixel_count()].to_vec(),
        500.0,
    )?
    .describing(0);
    let mut sequence = 0;
    for (label, moved) in [("applied as it is", false), ("moved to each frame", true)] {
        let gpu = mean(|| {
            sequence += 1;
            let depth = if moved {
                DepthInput::Tracked {
                    map: &model_map,
                    frame: sequence,
                }
            } else {
                DepthInput::Map(&model_map)
            };
            std::hint::black_box(blur.run(frame, depth, &config)?.bytes()?.to_vec());
            Ok(())
        })?;
        println!(
            "1280x720 background blur with a 640x480 depth map {label}: GPU {:.2} ms",
            gpu.as_secs_f64() * 1000.0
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
