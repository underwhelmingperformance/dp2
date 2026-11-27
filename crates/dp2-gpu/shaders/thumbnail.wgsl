// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Downsamples a frame of packed four-byte pixels by nearest-neighbour
// sampling, as downsample_preview in dp2-core does: destination pixel (x, y)
// takes source pixel (x * source width / destination width, y * source
// height / destination height), in integer arithmetic.

struct Sizes {
    source: vec2<u32>,
    destination: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination: array<u32>;
@group(0) @binding(2) var<uniform> sizes: Sizes;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= sizes.destination.x * sizes.destination.y {
        return;
    }
    let x = index % sizes.destination.x;
    let y = index / sizes.destination.x;
    let source_x = x * sizes.source.x / sizes.destination.x;
    let source_y = y * sizes.source.y / sizes.destination.y;
    destination[index] = source[source_y * sizes.source.x + source_x];
}
