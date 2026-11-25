// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU subject-depth selection against `auto_subject_depth_meters`.

use dp2_core::{DepthMap, Dimensions, auto_subject_depth_meters};
use dp2_gpu::{GpuContext, SubjectDepthPass};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// Depths in metres between about 0.3 and 12 with unusable values mixed in.
/// Rows in the middle of the frame are nearer, like a subject.
fn scene(width: usize, height: usize) -> Vec<f32> {
    let mut state: u32 = 0x1234_5678;
    (0..width * height)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = f32::from(state.to_be_bytes()[0]) / 255.0;
            let row = index / width;
            match index % 41 {
                7 => 0.0,
                13 => f32::INFINITY,
                19 => f32::NAN,
                29 => -2.0,
                _ if row > height / 3 && row < height * 2 / 3 => 0.6 + noise,
                _ => 3.0 + noise * 9.0,
            }
        })
        .collect()
}

#[rstest]
#[case::scene(48, 32, scene(48, 32))]
#[case::odd_size(37, 23, scene(37, 23))]
#[case::no_usable_depth(16, 8, vec![f32::NAN; 16 * 8])]
#[case::unusable_centre(
    8,
    8,
    (0_u8..64).map(|index| if (16..48).contains(&index) { 0.0 } else { 1.0 + f32::from(index) }).collect()
)]
#[case::one_depth(16, 8, vec![2.5; 16 * 8])]
#[case::one_pixel(1, 1, vec![4.0])]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_finds_the_cpu_subject_and_background(
    #[case] width: u32,
    #[case] height: u32,
    #[case] values: Vec<f32>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(width, height)?;
    let expected = auto_subject_depth_meters(&DepthMap::new(dimensions, values.clone(), 500.0)?);

    let context = GpuContext::new()?;
    let mut pass = SubjectDepthPass::new(&context, dimensions)?;
    let actual = pass.run(&values)?;

    assert_eq!(actual, expected);
    Ok(())
}
