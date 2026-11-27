// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU blur passes against the CPU background blur and depth-of-field
//! effects.

use dp2_core::{
    BackgroundBlurConfig, BackgroundBlurEffect, DepthMap, DepthOfFieldConfig, DepthOfFieldEffect,
    Dimensions, FrameEffect, PixelFormat, VideoFrame,
};
use dp2_gpu::{BackgroundBlurPass, DepthOfFieldPass, Frame, FrameLayout, GpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The largest difference in a channel that float rounding can explain. The
/// blur itself is integer arithmetic, but the mixing uses the GPU's division,
/// which is less exact than the CPU's.
const TOLERANCE: u8 = 1;

/// Which depths a case uses.
#[derive(Debug, Clone, Copy)]
enum Depths {
    /// The scene's depths, with the background far behind the subject.
    Scene,
    /// Usable depths only between 2.0 and 2.3 metres, so the lower bound of
    /// the span between subject and background applies.
    Shallow,
    /// No usable depth at all.
    Unusable,
}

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
                17 => -1.0,
                23 => f32::INFINITY,
                _ if row > height / 3 && row < height * 2 / 3 => 0.8 + noise,
                _ => 2.5 + noise * 8.0,
            }
        })
        .collect();
    (pixels, depths)
}

/// A case's frame and depth map, for both the CPU and the GPU.
struct Inputs {
    dimensions: Dimensions,
    pixels: Vec<u8>,
    depths: Vec<f32>,
    frame: VideoFrame,
    depth: DepthMap,
}

fn inputs(layout: FrameLayout, kind: Depths) -> Result<Inputs, Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, mut depths) = scene(45, 30);
    match kind {
        Depths::Scene => {}
        Depths::Shallow => {
            for (index, value) in depths.iter_mut().enumerate() {
                if value.is_finite() && *value > 0.0 {
                    *value = 2.0 + f32::from(u8::try_from(index % 30).unwrap_or(0)) / 100.0;
                }
            }
        }
        Depths::Unusable => depths.fill(f32::NAN),
    }
    let format = match layout {
        FrameLayout::Bgra8 => PixelFormat::Bgra8,
        FrameLayout::Rgba8 | FrameLayout::Nv12 => PixelFormat::Rgba8,
    };
    let frame = VideoFrame::packed(dimensions, format, 0, 0, pixels.clone())?;
    let depth = DepthMap::new(dimensions, depths.clone(), 500.0)?;
    Ok(Inputs {
        dimensions,
        pixels,
        depths,
        frame,
        depth,
    })
}

fn mismatches(expected: &[u8], actual: &[u8]) -> Vec<(usize, u8, u8)> {
    expected
        .iter()
        .zip(actual)
        .enumerate()
        .filter(|(_, (cpu, gpu))| cpu.abs_diff(**gpu) > TOLERANCE)
        .map(|(index, (cpu, gpu))| (index, *cpu, *gpu))
        .collect()
}

#[rstest]
#[case::radius_5(FrameLayout::Rgba8, 5, None, Depths::Scene)]
#[case::radius_16(FrameLayout::Rgba8, 16, None, Depths::Scene)]
#[case::radius_larger_than_the_frame(FrameLayout::Rgba8, 64, None, Depths::Scene)]
#[case::manual_threshold(FrameLayout::Rgba8, 10, Some(2.5), Depths::Scene)]
#[case::bgra(FrameLayout::Bgra8, 10, None, Depths::Scene)]
#[case::shallow(FrameLayout::Rgba8, 10, None, Depths::Shallow)]
#[case::no_usable_depth(FrameLayout::Rgba8, 10, None, Depths::Unusable)]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_background_blur_matches_the_cpu_effect(
    #[case] layout: FrameLayout,
    #[case] blur_radius: usize,
    #[case] threshold_meters: Option<f32>,
    #[case] kind: Depths,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = BackgroundBlurConfig {
        blur_radius,
        threshold_meters,
    };
    let Inputs {
        dimensions,
        pixels,
        depths,
        frame,
        depth,
    } = inputs(layout, kind)?;
    let expected = BackgroundBlurEffect::new(&config)?.apply(&frame, Some(&depth))?;

    let context = GpuContext::new()?;
    let mut pass = BackgroundBlurPass::new(&context, layout, dimensions)?;
    let actual = pass
        .run(Frame::new(layout, dimensions, &pixels)?, &depths, &config)?
        .bytes()?
        .to_vec();

    assert_eq!(
        (actual.len(), mismatches(expected.data()?, &actual)),
        (expected.data()?.len(), Vec::new())
    );
    Ok(())
}

#[rstest]
#[case::radius_5(FrameLayout::Rgba8, 5, None, Depths::Scene)]
#[case::radius_16(FrameLayout::Rgba8, 16, None, Depths::Scene)]
#[case::manual_focus(FrameLayout::Rgba8, 10, Some(4.0), Depths::Scene)]
#[case::bgra(FrameLayout::Bgra8, 10, None, Depths::Scene)]
#[case::shallow(FrameLayout::Rgba8, 10, None, Depths::Shallow)]
#[case::no_usable_depth(FrameLayout::Rgba8, 10, None, Depths::Unusable)]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_depth_of_field_matches_the_cpu_effect(
    #[case] layout: FrameLayout,
    #[case] blur_radius: usize,
    #[case] focus_meters: Option<f32>,
    #[case] kind: Depths,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = DepthOfFieldConfig {
        blur_radius,
        focus_meters,
    };
    let Inputs {
        dimensions,
        pixels,
        depths,
        frame,
        depth,
    } = inputs(layout, kind)?;
    let expected = DepthOfFieldEffect::new(&config)?.apply(&frame, Some(&depth))?;

    let context = GpuContext::new()?;
    let mut pass = DepthOfFieldPass::new(&context, layout, dimensions)?;
    let actual = pass
        .run(Frame::new(layout, dimensions, &pixels)?, &depths, &config)?
        .bytes()?
        .to_vec();

    assert_eq!(
        (actual.len(), mismatches(expected.data()?, &actual)),
        (expected.data()?.len(), Vec::new())
    );
    Ok(())
}
