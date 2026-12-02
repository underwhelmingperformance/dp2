// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Writes a pyramid level at half the size of the level before it, as
// Plane::halved in dp2-core does: each sample is the rounded mean of two by
// two samples.

struct Params {
    source: vec2<u32>,
    destination: vec2<u32>,
    // Where the two levels start in `pyramids`.
    source_offset: u32,
    destination_offset: u32,
}

@group(0) @binding(0) var<storage, read_write> pyramids: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.destination.x || id.y >= params.destination.y {
        return;
    }
    let top = params.source_offset + 2u * id.y * params.source.x + 2u * id.x;
    let bottom = top + params.source.x;
    let sum = pyramids[top] + pyramids[top + 1u] + pyramids[bottom] + pyramids[bottom + 1u];
    pyramids[params.destination_offset + id.y * params.destination.x + id.x] = (sum + 2u) / 4u;
}
