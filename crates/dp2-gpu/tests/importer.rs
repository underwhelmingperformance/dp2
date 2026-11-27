// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU importer against the CPU importer.

use std::sync::Arc;

use dp2_core::{
    CaptureFormat, CapturedFrame, CpuImporter, Dimensions, FrameImporter, PixelFormat, VideoFrame,
};
use dp2_gpu::{GpuImporter, GpuPolicy, LazyGpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// Deterministic bytes for a buffer of `len` bytes.
fn bytes(len: usize) -> Vec<u8> {
    let mut state: u32 = 0x1234_5678;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state.to_be_bytes()[0]
        })
        .collect()
}

/// What the tests compare: where the pixels are, the frame's metadata, and
/// its colours.
fn summary(
    frame: &VideoFrame,
) -> Result<(bool, Dimensions, u64, u64, Vec<u8>), dp2_core::FrameError> {
    Ok((
        frame.device().is_some(),
        frame.dimensions(),
        frame.timestamp_ns(),
        frame.sequence(),
        frame.to_rgb8()?,
    ))
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn mjpeg_frames_are_decoded_and_uploaded() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(48, 32)?;
    let pixels = bytes(48 * 32 * 3);
    let mut jpeg = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpeg, 90).encode(
        &pixels,
        48,
        32,
        jpeg_encoder::ColorType::Rgb,
    )?;
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Mjpeg, &jpeg, 0, 11, 12);
    let expected = CpuImporter.import(&captured)?;

    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));
    let actual = importer.import(&captured)?;

    let mut expected_summary = summary(&expected)?;
    expected_summary.0 = true;
    assert_eq!(summary(&actual)?, expected_summary);
    Ok(())
}

#[rstest]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn gpu_imports_match_cpu_imports(
    #[values(
        CaptureFormat::Rgba,
        CaptureFormat::Rgbx,
        CaptureFormat::Bgra,
        CaptureFormat::Bgrx,
        CaptureFormat::Rgb,
        CaptureFormat::Bgr,
        CaptureFormat::Yuy2,
        CaptureFormat::I420,
        CaptureFormat::Nv12
    )]
    format: CaptureFormat,
    #[values((45, 30), (7, 5))] size: (u32, u32),
    #[values(0, 7)] row_padding: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(size.0, size.1)?;
    let width = size.0 as usize;
    let bytes_per_pixel = match format {
        CaptureFormat::Rgb | CaptureFormat::Bgr => 3,
        CaptureFormat::Yuy2 => 2,
        _ => 4,
    };
    let packed_row = width * bytes_per_pixel;
    let stride = if row_padding == 0 {
        0
    } else {
        packed_row + row_padding
    };
    let raw = bytes((packed_row + row_padding) * (size.1 as usize) * 2 + 3);
    let captured = CapturedFrame::new(dimensions, format, &raw, stride, 11, 12);
    let expected = CpuImporter.import(&captured)?;

    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));
    let actual = importer.import(&captured)?;

    let mut expected_summary = summary(&expected)?;
    expected_summary.0 = true;
    assert_eq!(
        (summary(&actual)?, actual.format()),
        (expected_summary, PixelFormat::Rgba8)
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn importers_without_a_gpu_import_on_the_cpu() -> Result<(), Box<dyn std::error::Error>> {
    let raw = bytes(6 * 4 * 3);
    let captured = CapturedFrame::new(Dimensions::new(6, 4)?, CaptureFormat::Rgb, &raw, 0, 1, 2);

    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Off)));

    assert_eq!(importer.import(&captured)?, CpuImporter.import(&captured)?);
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn imported_frames_keep_their_pixels_while_later_frames_arrive()
-> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(8, 2)?;
    let first_raw = bytes(8 * 2 * 4);
    let second_raw: Vec<u8> = first_raw.iter().map(|byte| byte ^ 0xff).collect();
    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));

    let first = importer.import(&CapturedFrame::new(
        dimensions,
        CaptureFormat::Rgba,
        &first_raw,
        0,
        0,
        1,
    ))?;
    let second = importer.import(&CapturedFrame::new(
        dimensions,
        CaptureFormat::Rgba,
        &second_raw,
        0,
        0,
        2,
    ))?;

    assert_eq!(
        (first.data()?, second.data()?),
        (first_raw.as_slice(), second_raw.as_slice())
    );
    Ok(())
}
