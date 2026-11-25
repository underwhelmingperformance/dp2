// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU preprocessing pass against the CPU path that it replaces.

use dp2_core::Dimensions;
use dp2_depth::frame_to_nchw_f32;
use dp2_gpu::{GpuContext, Nv12Frame, Preprocessor};
use dp2_pipewire::{SpaVideoFormat, decode_spa_frame};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The largest difference that float rounding can explain. Vulkan allows
/// the shader's division to be less exact than the CPU's.
const TOLERANCE: f32 = 1e-5;

/// Deterministic NV12 bytes for a frame of `width` by `height`.
fn nv12(width: u32, height: u32) -> Vec<u8> {
    let len = (width * height + width.div_ceil(2) * height.div_ceil(2) * 2) as usize;
    let mut state: u32 = 0x2545_f491;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state.to_be_bytes()[0]
        })
        .collect()
}

#[rstest]
#[case::same_size((4, 4), (4, 4))]
#[case::smaller((64, 48), (32, 24))]
#[case::larger_from_odd_dimensions((7, 5), (16, 9))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_tensor_matches_the_cpu_tensor(
    #[case] input: (u32, u32),
    #[case] target: (u32, u32),
) -> Result<(), Box<dyn std::error::Error>> {
    let input = Dimensions::new(input.0, input.1)?;
    let target = Dimensions::new(target.0, target.1)?;
    let bytes = nv12(input.width(), input.height());

    let frame = decode_spa_frame(
        &bytes,
        input.width() as usize,
        input,
        SpaVideoFormat::Nv12,
        0,
        0,
    )?;
    let expected: Vec<f32> = frame_to_nchw_f32(&frame, target).iter().copied().collect();
    let context = GpuContext::new()?;
    let mut pass = Preprocessor::new(&context, input, target)?;
    let actual = pass.run(&Nv12Frame::new(input, &bytes)?)?.to_vec();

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
