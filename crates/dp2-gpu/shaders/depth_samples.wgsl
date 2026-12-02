// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The weighted average of depth samples, shared by the shaders that
// interpolate a depth map. build.rs puts this file in front of each of them.
// The arithmetic follows weighted_depth in dp2-core: a sample that is not
// finite and above zero is left out. With no usable sample, the result is
// infinite if a sample was infinite, and otherwise zero.

// The bit pattern of +inf. Patterns at or above it are infinite, NaN or
// negative.
const INFINITY_BITS: u32 = 0x7f800000u;

struct Accumulated {
    sum: f32,
    weight: f32,
    infinite: bool,
}

// Adds one sample to the weighted average if it is finite and above zero,
// and otherwise records whether it was infinite.
fn accumulate(so_far: Accumulated, value: f32, weight: f32) -> Accumulated {
    let bits = bitcast<u32>(value);
    if bits != 0u && bits < INFINITY_BITS {
        return Accumulated(so_far.sum + value * weight, so_far.weight + weight, so_far.infinite);
    }
    let infinite = (bits & 0x7fffffffu) == INFINITY_BITS;
    return Accumulated(so_far.sum, so_far.weight, so_far.infinite || infinite);
}

// The bit pattern of the average, so that a shader can store +inf.
fn average_bits(total: Accumulated) -> u32 {
    if total.weight > 0.0 {
        return bitcast<u32>(total.sum / total.weight);
    }
    if total.infinite {
        return INFINITY_BITS;
    }
    return 0u;
}
