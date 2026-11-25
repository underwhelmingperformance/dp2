// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Converts an NV12 frame to the depth model's input tensor: planar RGB (NCHW)
// in [0, 1]. The conversion follows yuv_to_rgb in dp2-pipewire.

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

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let destination = sizes.destination;
    if id.x >= destination.x || id.y >= destination.y {
        return;
    }
    let value = resample(id.xy, sizes.source, destination);
    let plane = destination.x * destination.y;
    let pixel = id.y * destination.x + id.x;
    tensor[pixel] = value.r;
    tensor[plane + pixel] = value.g;
    tensor[2u * plane + pixel] = value.b;
}
