// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared by the per-pixel effect shaders. build.rs puts this file in front of
// each of them. Pixels are four bytes, RGBA or BGRA, packed into a u32, and
// each effect's settings start with a flag that says which.

@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<storage, read> depth: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

// The bit pattern of +inf. Patterns at or above it are infinite, NaN or
// negative.
const INFINITY_BITS: u32 = 0x7f800000u;

// Whether a depth is finite and above zero, which the CPU effects check with
// is_finite() and > 0.0.
fn usable(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return bits != 0u && bits < INFINITY_BITS;
}

fn pixel(index: u32, bgra: bool) -> vec3<f32> {
    let packed = pixels[index];
    let bytes = vec3<u32>(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
    return vec3<f32>(select(bytes, bytes.zyx, bgra));
}

// Writes RGB with an opaque alpha in the frame's layout, as
// VideoFrame::from_rgb8 does.
fn store(index: u32, rgb: vec3<u32>, bgra: bool) {
    let bytes = select(rgb, rgb.zyx, bgra);
    output[index] = bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (255u << 24u);
}

// Rounds half away from zero and clamps to a byte, as f32::round followed
// by clamp does.
fn round_byte(value: f32) -> u32 {
    return u32(clamp(floor(value + 0.5), 0.0, 255.0));
}

// The CPU effects' lerp_rgb.
fn lerp_rgb(start: vec3<f32>, end: vec3<f32>, alpha: f32) -> vec3<u32> {
    let t = clamp(alpha, 0.0, 1.0);
    let inverse = 1.0 - t;
    let mixed = start * inverse + end * t;
    return vec3<u32>(round_byte(mixed.x), round_byte(mixed.y), round_byte(mixed.z));
}
