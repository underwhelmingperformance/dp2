// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Resizes a depth map to the frame's size. The arithmetic follows
// resize_depth_bilinear in dp2-core step by step: bilinear interpolation with
// half-pixel centres over the samples that are finite and above zero.

struct Sizes {
    source: vec2<u32>,
    destination: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
// The resized values as bit patterns, so the shader can write +inf.
@group(0) @binding(1) var<storage, read_write> resized: array<u32>;
@group(0) @binding(2) var<uniform> sizes: Sizes;

struct Axis {
    first: u32,
    second: u32,
    fraction: f32,
}

// The source samples for one output index along an axis, as sample_axis in
// dp2-core computes them.
fn axis(index: u32, source_len: u32, destination_len: u32) -> Axis {
    if source_len <= 1u {
        return Axis(0u, 0u, 0.0);
    }
    let coordinate = (f32(index) + 0.5) * f32(source_len) / f32(destination_len) - 0.5;
    let clamped = clamp(coordinate, 0.0, f32(source_len - 1u));
    let first = u32(floor(clamped));
    let second = min(first + 1u, source_len - 1u);
    return Axis(first, second, clamp(clamped - f32(first), 0.0, 1.0));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= sizes.destination.x * sizes.destination.y {
        return;
    }
    let across = axis(id.x % sizes.destination.x, sizes.source.x, sizes.destination.x);
    let down = axis(id.x / sizes.destination.x, sizes.source.y, sizes.destination.y);
    let fx = across.fraction;
    let fy = down.fraction;
    let top = down.first * sizes.source.x;
    let bottom = down.second * sizes.source.x;

    var total = Accumulated(0.0, 0.0, false);
    total = accumulate(total, source[top + across.first], (1.0 - fx) * (1.0 - fy));
    total = accumulate(total, source[top + across.second], fx * (1.0 - fy));
    total = accumulate(total, source[bottom + across.first], (1.0 - fx) * fy);
    total = accumulate(total, source[bottom + across.second], fx * fy);
    resized[id.x] = average_bits(total);
}
