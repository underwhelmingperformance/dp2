// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU preprocessing pass against the CPU path that it replaces.

use std::sync::Arc;

use dp2_core::{
    CaptureFormat, CapturedFrame, CpuImporter, Dimensions, FrameError, FrameImporter, PixelFormat,
    VideoFrame,
};
use dp2_depth::frame_to_nchw_f32;
use dp2_gpu::{
    Frame, FrameLayout, GpuContext, GpuFrame, GpuImporter, GpuPolicy, LazyGpuContext, Preprocessor,
};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The largest difference that float rounding can explain. Vulkan allows
/// the shader's division to be less exact than the CPU's.
const TOLERANCE: f32 = 1e-5;

/// Deterministic bytes for a frame of `width` by `height` laid out as
/// `layout`.
fn bytes(layout: FrameLayout, width: u32, height: u32) -> Result<Vec<u8>, FrameError> {
    let len = layout.byte_len(Dimensions::new(width, height)?);
    let mut state: u32 = 0x2545_f491;
    Ok((0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state.to_be_bytes()[0]
        })
        .collect())
}

/// The CPU frame for `bytes`, imported as the CPU importer imports captured
/// buffers.
fn cpu_frame(
    layout: FrameLayout,
    input: Dimensions,
    bytes: &[u8],
) -> Result<VideoFrame, Box<dyn std::error::Error>> {
    Ok(match layout {
        FrameLayout::Nv12 => CpuImporter.import(&CapturedFrame::new(
            input,
            CaptureFormat::Nv12,
            bytes,
            0,
            0,
            0,
        ))?,
        FrameLayout::Rgba8 => VideoFrame::packed(input, PixelFormat::Rgba8, 0, 0, bytes.to_vec())?,
        FrameLayout::Bgra8 => VideoFrame::packed(input, PixelFormat::Bgra8, 0, 0, bytes.to_vec())?,
    })
}

#[rstest]
#[case::same_size(FrameLayout::Nv12, (4, 4), (4, 4))]
#[case::smaller(FrameLayout::Nv12, (64, 48), (32, 24))]
#[case::a_third_of_the_width(FrameLayout::Nv12, (96, 54), (32, 24))]
#[case::narrower_and_taller(FrameLayout::Rgba8, (64, 18), (40, 30))]
#[case::larger_from_odd_dimensions(FrameLayout::Nv12, (7, 5), (16, 9))]
#[case::rgba(FrameLayout::Rgba8, (64, 48), (40, 30))]
#[case::bgra_from_odd_dimensions(FrameLayout::Bgra8, (7, 5), (16, 9))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_tensor_matches_the_cpu_tensor(
    #[case] layout: FrameLayout,
    #[case] input: (u32, u32),
    #[case] target: (u32, u32),
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = bytes(layout, input.0, input.1)?;
    let input = Dimensions::new(input.0, input.1)?;
    let target = Dimensions::new(target.0, target.1)?;

    let frame = cpu_frame(layout, input, &bytes)?;
    let expected: Vec<f32> = frame_to_nchw_f32(&frame, target)?.iter().copied().collect();
    let context = GpuContext::new()?;
    let mut pass = Preprocessor::new(&context, layout, input, target)?;
    let actual = pass.run(&Frame::new(layout, input, &bytes)?)?.to_vec();

    let mismatches: Vec<(usize, f32, f32)> = expected
        .iter()
        .zip(&actual)
        .enumerate()
        .filter(|(_, (cpu, gpu))| (*cpu - *gpu).abs() > TOLERANCE)
        .map(|(index, (cpu, gpu))| (index, *cpu, *gpu))
        .collect();
    assert_eq!((actual.len(), mismatches), (expected.len(), Vec::new()));
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device that exports DMA-BUFs, which lavapipe cannot"]
fn dma_buf_export_tensor_matches_the_host_tensor() -> Result<(), Box<dyn std::error::Error>> {
    let layout = FrameLayout::Nv12;
    let bytes = bytes(layout, 64, 48)?;
    let input = Dimensions::new(64, 48)?;
    let target = Dimensions::new(40, 30)?;
    let frame = Frame::new(layout, input, &bytes)?;
    let context = GpuContext::new()?;
    let mut host = Preprocessor::new(&context, layout, input, target)?;
    let expected = host.run(&frame)?.to_vec();

    let mut exported = Preprocessor::new_exported(&context, layout, input, target)?;
    let actual = exported.run(&frame)?.to_vec();
    let memory = exported
        .exported_tensor()
        .ok_or("the tensor is not exported")?;
    let in_dma_buf = memory.bytes()[..actual.len() * 4].to_vec();
    let actual_bytes: Vec<u8> = actual
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();

    assert_eq!(
        (actual, in_dma_buf, host.exported_tensor().is_none()),
        (expected, actual_bytes, true)
    );
    Ok(())
}

#[rstest]
#[case::smaller(CaptureFormat::Nv12, (64, 48), (40, 30))]
#[case::larger_from_odd_dimensions(CaptureFormat::Yuy2, (7, 5), (16, 9))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn imported_gpu_frames_give_the_cpu_tensor(
    #[case] format: CaptureFormat,
    #[case] input: (u32, u32),
    #[case] target: (u32, u32),
) -> Result<(), Box<dyn std::error::Error>> {
    let raw = bytes(FrameLayout::Rgba8, input.0, input.1)?;
    let input = Dimensions::new(input.0, input.1)?;
    let target = Dimensions::new(target.0, target.1)?;
    let captured = CapturedFrame::new(input, format, &raw, 0, 0, 0);
    let expected: Vec<f32> = frame_to_nchw_f32(&CpuImporter.import(&captured)?, target)?
        .iter()
        .copied()
        .collect();

    let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let imported = GpuImporter::new(Arc::clone(&lazy)).import(&captured)?;
    let gpu = imported
        .device()
        .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        .ok_or("the importer did not return a GPU frame")?;
    let context = lazy.get().ok_or("no Vulkan device")?;
    let mut pass = Preprocessor::new(context, FrameLayout::Rgba8, input, target)?;
    let actual = pass.run_gpu_frame(gpu)?.to_vec();

    let mismatches: Vec<(usize, f32, f32)> = expected
        .iter()
        .zip(&actual)
        .enumerate()
        .filter(|(_, (cpu, gpu))| (*cpu - *gpu).abs() > TOLERANCE)
        .map(|(index, (cpu, gpu))| (index, *cpu, *gpu))
        .collect();
    assert_eq!((actual.len(), mismatches), (expected.len(), Vec::new()));
    Ok(())
}
