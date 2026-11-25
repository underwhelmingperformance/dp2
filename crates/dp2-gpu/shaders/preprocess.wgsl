// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Converts an NV12 frame to RGB and resizes it into the model's input tensor:
// planar RGB (NCHW) in [0, 1]. The arithmetic follows the CPU path in
// dp2-pipewire (yuv_to_rgb) and dp2-depth (frame_to_nchw_f32) step by step,
// so both produce the same tensor apart from float rounding.

struct Sizes {
    source: vec2<u32>,
    destination: vec2<u32>,
}

@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var chroma: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> tensor: array<f32>;
@group(0) @binding(3) var<uniform> sizes: Sizes;

fn byte(value: f32) -> i32 {
    return i32(round(value * 255.0));
}

// BT.601 limited range in fixed point, rounded and clamped to a byte.
fn rgb(x: u32, y: u32) -> vec3<f32> {
    let shifted_luma = byte(textureLoad(luma, vec2<u32>(x, y), 0).r) - 16;
    let pair = textureLoad(chroma, vec2<u32>(x / 2u, y / 2u), 0);
    let cb = byte(pair.r) - 128;
    let cr = byte(pair.g) - 128;
    let red = (298 * shifted_luma + 409 * cr + 128) >> 8u;
    let green = (298 * shifted_luma - 100 * cb - 208 * cr + 128) >> 8u;
    let blue = (298 * shifted_luma + 516 * cb + 128) >> 8u;
    return vec3<f32>(clamp(vec3<i32>(red, green, blue), vec3<i32>(0), vec3<i32>(255)));
}

struct Axis {
    first: u32,
    second: u32,
    fraction: f32,
}

// The source samples for one output index along an axis, with half-pixel
// centres.
fn axis(index: u32, source: u32, destination: u32) -> Axis {
    if source <= 1u {
        return Axis(0u, 0u, 0.0);
    }
    let coordinate = (f32(index) + 0.5) * f32(source) / f32(destination) - 0.5;
    let clamped = clamp(coordinate, 0.0, f32(source - 1u));
    let first = u32(floor(clamped));
    let second = min(first + 1u, source - 1u);
    return Axis(first, second, clamp(clamped - f32(first), 0.0, 1.0));
}

fn lerp(start: vec3<f32>, end: vec3<f32>, fraction: f32) -> vec3<f32> {
    return start + (end - start) * fraction;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let destination = sizes.destination;
    if id.x >= destination.x || id.y >= destination.y {
        return;
    }
    let across = axis(id.x, sizes.source.x, destination.x);
    let down = axis(id.y, sizes.source.y, destination.y);
    let top = lerp(rgb(across.first, down.first), rgb(across.second, down.first), across.fraction);
    let bottom = lerp(rgb(across.first, down.second), rgb(across.second, down.second), across.fraction);
    let value = lerp(top, bottom, down.fraction) / 255.0;

    let plane = destination.x * destination.y;
    let pixel = id.y * destination.x + id.x;
    tensor[pixel] = value.r;
    tensor[plane + pixel] = value.g;
    tensor[2u * plane + pixel] = value.b;
}
