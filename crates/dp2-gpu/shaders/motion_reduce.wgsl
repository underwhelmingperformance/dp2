// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Reduces a frame to its brightness at the size of the finest pyramid level,
// as LumaPyramid::new in dp2-core does: each sample is the rounded mean
// brightness of a block of frame pixels. Pixels are four bytes, RGBA or
// BGRA, packed into a u32.

struct Params {
    frame: vec2<u32>,
    level: vec2<u32>,
    block: vec2<u32>,
    // Where the level starts in `pyramids`.
    offset: u32,
    bgra: u32,
}

@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> pyramids: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

// The brightness of a pixel, with the BT.601 weights in fixed point.
fn luma(packed: u32) -> u32 {
    let first = packed & 255u;
    let green = (packed >> 8u) & 255u;
    let third = (packed >> 16u) & 255u;
    let red = select(first, third, params.bgra != 0u);
    let blue = select(third, first, params.bgra != 0u);
    return (77u * red + 150u * green + 29u * blue + 128u) >> 8u;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.level.x || id.y >= params.level.y {
        return;
    }
    var sum = 0u;
    for (var row = 0u; row < params.block.y; row++) {
        let start = (id.y * params.block.y + row) * params.frame.x + id.x * params.block.x;
        for (var column = 0u; column < params.block.x; column++) {
            sum += luma(pixels[start + column]);
        }
    }
    let count = params.block.x * params.block.y;
    pyramids[params.offset + id.y * params.level.x + id.x] = (sum + count / 2u) / count;
}
