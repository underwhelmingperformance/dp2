// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU depth-map pass against the CPU depth-map effect.

use dp2_core::{
    Colormap, DepthMap, DepthMapConfig, DepthMapEffect, DepthRange, Dimensions, FrameEffect,
    PixelFormat, VideoFrame,
};
use dp2_gpu::{DepthMapPass, FrameLayout, GpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The largest difference in a channel that float rounding can explain. A
/// value that lands next to a rounding boundary can round either way.
const TOLERANCE: u8 = 1;

/// Depths in metres between about 0.3 and 12, with values that the effect
/// treats as unusable mixed in: zero, negative, infinite and NaN.
fn depths(len: usize) -> Vec<f32> {
    let mut state: u32 = 0x9e37_79b9;
    (0..len)
        .map(|index| match index % 37 {
            5 => 0.0,
            11 => -1.0,
            17 => f32::INFINITY,
            23 => f32::NAN,
            _ => {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0.3 + f32::from(state.to_be_bytes()[0]) / 255.0 * 11.7
            }
        })
        .collect()
}

fn config(colormap: Colormap, invert: bool, range: Option<DepthRange>) -> DepthMapConfig {
    DepthMapConfig {
        colormap,
        range,
        invert,
    }
}

#[rstest]
#[case::turbo(depths(48 * 32), config(Colormap::Turbo, false, None))]
#[case::viridis_inverted(depths(48 * 32), config(Colormap::Viridis, true, None))]
#[case::magma(depths(48 * 32), config(Colormap::Magma, false, None))]
#[case::grayscale_inverted(depths(48 * 32), config(Colormap::Grayscale, true, None))]
#[case::configured_range(
    depths(48 * 32),
    config(Colormap::Turbo, false, DepthRange::new(1.0, 6.0).ok())
)]
#[case::no_usable_depth(vec![f32::NAN; 48 * 32], config(Colormap::Turbo, true, None))]
#[case::one_depth(vec![2.5; 48 * 32], config(Colormap::Viridis, false, None))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_colours_match_the_cpu_effect(
    #[case] values: Vec<f32>,
    #[case] config: DepthMapConfig,
    #[values(FrameLayout::Rgba8, FrameLayout::Bgra8)] layout: FrameLayout,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(48, 32)?;
    let format = match layout {
        FrameLayout::Bgra8 => PixelFormat::Bgra8,
        FrameLayout::Rgba8 | FrameLayout::Nv12 => PixelFormat::Rgba8,
    };
    let frame = VideoFrame::packed(
        dimensions,
        format,
        0,
        0,
        vec![0; dimensions.pixel_count() * 4],
    )?;
    let depth = DepthMap::new(dimensions, values.clone(), 500.0)?;
    let expected = DepthMapEffect::new(&config).apply(&frame, Some(&depth))?;

    let context = GpuContext::new()?;
    let mut pass = DepthMapPass::new(&context, layout, dimensions)?;
    let actual = pass.run(&values, &config)?.bytes()?.to_vec();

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
