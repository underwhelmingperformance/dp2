// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU background replacement pass against the CPU effect.

use dp2_core::{
    BackdropStyle, BackgroundReplaceConfig, BackgroundReplaceEffect, DepthMap, Dimensions,
    FrameEffect, PixelFormat, VideoFrame,
};
use dp2_gpu::{BackgroundReplacePass, Frame, FrameLayout, GpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The largest difference in a channel that float rounding can explain. The
/// GPU's division is less exact than the CPU's, so a value next to a
/// rounding boundary can round either way.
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

fn config(backdrop: BackdropStyle, threshold_meters: Option<f32>) -> BackgroundReplaceConfig {
    BackgroundReplaceConfig {
        backdrop,
        threshold_meters,
    }
}

#[rstest]
#[case::gradient(FrameLayout::Rgba8, (45, 30), config(BackdropStyle::Gradient, None), Depths::Scene)]
#[case::solid(FrameLayout::Rgba8, (45, 30), config(BackdropStyle::Solid([12, 200, 99]), None), Depths::Scene)]
#[case::manual_threshold(FrameLayout::Rgba8, (45, 30), config(BackdropStyle::Gradient, Some(2.5)), Depths::Scene)]
#[case::bgra(FrameLayout::Bgra8, (45, 30), config(BackdropStyle::Gradient, None), Depths::Scene)]
#[case::shallow(FrameLayout::Rgba8, (45, 30), config(BackdropStyle::Gradient, None), Depths::Shallow)]
#[case::one_column(FrameLayout::Rgba8, (1, 30), config(BackdropStyle::Gradient, None), Depths::Scene)]
#[case::no_usable_depth(FrameLayout::Rgba8, (45, 30), config(BackdropStyle::Gradient, None), Depths::Unusable)]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_background_matches_the_cpu_effect(
    #[case] layout: FrameLayout,
    #[case] size: (usize, usize),
    #[case] config: BackgroundReplaceConfig,
    #[case] kind: Depths,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(u32::try_from(size.0)?, u32::try_from(size.1)?)?;
    let (pixels, mut depths) = scene(size.0, size.1);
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
    let expected = BackgroundReplaceEffect::new(&config)?.apply(&frame, Some(&depth))?;

    let context = GpuContext::new()?;
    let mut pass = BackgroundReplacePass::new(&context, layout, dimensions)?;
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
