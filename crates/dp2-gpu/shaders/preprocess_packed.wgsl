// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Converts a frame with four bytes per pixel to the depth model's input
// tensor: planar RGB (NCHW) in [0, 1]. The image's format puts the channels
// in RGBA order, for BGRA frames too.

@group(0) @binding(0) var pixels: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> tensor: array<f32>;
@group(0) @binding(2) var<uniform> sizes: Sizes;

fn rgb(x: u32, y: u32) -> vec3<f32> {
    return round(textureLoad(pixels, vec2<u32>(x, y), 0).rgb * 255.0);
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
