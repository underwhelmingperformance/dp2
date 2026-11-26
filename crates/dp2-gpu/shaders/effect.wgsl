// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared by the per-pixel effect shaders. build.rs puts this file in front of
// each of them. Pixels are four bytes, RGBA or BGRA, packed into a u32, and
// each effect's settings start with a flag that says which.

@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<storage, read> depth: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
// Two words about the whole depth map, found by other shaders first in the
// same submission: the subject and background depths for the effects that
// scale to the scene, or the bit patterns of the nearest and farthest usable
// depths for the effects that colour depth.
@group(0) @binding(4) var<storage, read> statistics: array<u32, 2>;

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

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & INFINITY_BITS) != INFINITY_BITS;
}

fn subject_depth() -> f32 {
    return bitcast<f32>(statistics[0]);
}

fn background_depth() -> f32 {
    return bitcast<f32>(statistics[1]);
}

// The CPU effects' smoothstep, which treats a non-finite depth as background.
fn smooth_step(edge0: f32, edge1: f32, x: f32) -> f32 {
    if !finite(x) {
        return 1.0;
    }
    let width = max(edge1 - edge0, 1e-5);
    let t = clamp((x - edge0) / width, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// The cutoff and feather between foreground and background, as
// resolve_cutoff_and_feather computes them: from a manual threshold when the
// effect has one, otherwise from the subject and background depths.
fn cutoff_and_feather(manual: bool, threshold: f32) -> vec2<f32> {
    if manual {
        return vec2<f32>(threshold, clamp(threshold * 0.14, 0.05, 0.45));
    }
    let subject = subject_depth();
    let span = max(max(background_depth() - subject, subject * 0.25), 0.05);
    return vec2<f32>(subject + span * 0.40, max(span * 0.28, 0.03));
}

// The CPU effects' lerp_rgb.
fn lerp_rgb(start: vec3<f32>, end: vec3<f32>, alpha: f32) -> vec3<u32> {
    let t = clamp(alpha, 0.0, 1.0);
    let inverse = 1.0 - t;
    let mixed = start * inverse + end * t;
    return vec3<u32>(round_byte(mixed.x), round_byte(mixed.y), round_byte(mixed.z));
}
