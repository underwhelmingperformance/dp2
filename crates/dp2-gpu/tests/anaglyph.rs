// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU anaglyph pass against the CPU anaglyph effect.

use dp2_core::{
    Anaglyph3dConfig, Anaglyph3dEffect, AnaglyphStrength, DepthMap, Dimensions, FrameEffect,
    PixelFormat, VideoFrame,
};
use dp2_gpu::{AnaglyphPass, Frame, FrameLayout, GpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The anaglyph copies bytes, so the GPU must produce exactly the CPU's
/// output.
const TOLERANCE: u8 = 0;

/// Deterministic pixel bytes and depths for a scene with a near band across
/// the middle and unusable depths mixed in.
fn scene(width: usize, height: usize) -> (Vec<u8>, Vec<f32>) {
    let mut state: u32 = 0x0bad_cafe;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state.to_be_bytes()[0]
    };
    let pixels = (0..width * height * 4).map(|_| next()).collect();
    let depths = (0..width * height)
        .map(|index| {
            let row = index / width;
            let noise = f32::from(next()) / 255.0;
            match index % 31 {
                3 => 0.0,
                11 => f32::NAN,
                _ if row > height / 3 && row < height * 2 / 3 => 0.8 + noise,
                _ => 2.5 + noise * 8.0,
            }
        })
        .collect();
    (pixels, depths)
}

#[rstest]
#[case::subtle(FrameLayout::Rgba8, (45, 30), AnaglyphStrength::Subtle, None)]
#[case::medium(FrameLayout::Rgba8, (45, 30), AnaglyphStrength::Medium, None)]
#[case::strong(FrameLayout::Rgba8, (45, 30), AnaglyphStrength::Strong, None)]
#[case::bgra(FrameLayout::Bgra8, (45, 30), AnaglyphStrength::Strong, None)]
#[case::wide(FrameLayout::Rgba8, (200, 10), AnaglyphStrength::Strong, None)]
#[case::one_wide(FrameLayout::Rgba8, (1, 10), AnaglyphStrength::Strong, None)]
#[case::one_depth(FrameLayout::Rgba8, (45, 30), AnaglyphStrength::Medium, Some(2.5))]
#[case::no_usable_depth(FrameLayout::Rgba8, (45, 30), AnaglyphStrength::Medium, Some(f32::NAN))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_anaglyph_matches_the_cpu_effect(
    #[case] layout: FrameLayout,
    #[case] size: (usize, usize),
    #[case] strength: AnaglyphStrength,
    #[case] every_depth: Option<f32>,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = Anaglyph3dConfig { strength };
    let dimensions = Dimensions::new(u32::try_from(size.0)?, u32::try_from(size.1)?)?;
    let (pixels, mut depths) = scene(size.0, size.1);
    if let Some(value) = every_depth {
        depths.fill(value);
    }
    let format = match layout {
        FrameLayout::Bgra8 => PixelFormat::Bgra8,
        FrameLayout::Rgba8 | FrameLayout::Nv12 => PixelFormat::Rgba8,
    };
    let frame = VideoFrame::packed(dimensions, format, 0, 0, pixels.clone())?;
    let depth = DepthMap::new(dimensions, depths.clone(), 500.0)?;
    let expected = Anaglyph3dEffect::new(config).apply(&frame, Some(&depth))?;

    let context = GpuContext::new()?;
    let mut pass = AnaglyphPass::new(&context, layout, dimensions)?;
    let actual = pass
        .run(Frame::new(layout, dimensions, &pixels)?, &depths, &config)?
        .bytes()?
        .to_vec();

    let mismatches: Vec<(usize, u8, u8)> = expected
        .data()?
        .iter()
        .zip(&actual)
        .enumerate()
        .filter(|(_, (cpu, gpu))| cpu.abs_diff(**gpu) > TOLERANCE)
        .map(|(index, (cpu, gpu))| (index, *cpu, *gpu))
        .collect();
    assert_eq!(
        (actual.len(), mismatches),
        (expected.data()?.len(), Vec::new())
    );
    Ok(())
}
