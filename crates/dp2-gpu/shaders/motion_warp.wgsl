// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Moves a depth map, which describes the reference frame, to where the scene
// is in the current frame, as MotionField::warp in dp2-core does: each value
// is the map's depth at the position that the sample's vector points to.

struct Params {
    map: vec2<u32>,
    // The size of the finest level's vectors, and where they start in
    // `fields`, counted in vectors.
    field_size: vec2<u32>,
    field: u32,
}

@group(0) @binding(0) var<storage, read> reference: array<f32>;
// The moved values as bit patterns, so the shader can write +inf.
@group(0) @binding(1) var<storage, read_write> moved: array<u32>;
@group(0) @binding(2) var<storage, read> fields: array<i32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.map.x * params.map.y {
        return;
    }
    let x = id.x % params.map.x;
    let y = id.x / params.map.x;
    let column = min(x * params.field_size.x / params.map.x, params.field_size.x - 1u);
    let row = min(y * params.field_size.y / params.map.y, params.field_size.y - 1u);
    let index = 2u * (params.field + row * params.field_size.x + column);
    let vector = vec2<i32>(fields[index], fields[index + 1u]);
    if vector.x == 0 && vector.y == 0 {
        moved[id.x] = bitcast<u32>(reference[id.x]);
        return;
    }

    let scale = vec2<f32>(params.map) / vec2<f32>(params.field_size);
    let position = clamp(
        vec2<f32>(f32(x), f32(y)) + vec2<f32>(vector) * scale,
        vec2<f32>(0.0),
        vec2<f32>(params.map - vec2<u32>(1u)),
    );
    let first = vec2<u32>(floor(position));
    let second = min(first + vec2<u32>(1u), params.map - vec2<u32>(1u));
    let fraction = position - vec2<f32>(first);
    let top = first.y * params.map.x;
    let bottom = second.y * params.map.x;

    var total = Accumulated(0.0, 0.0, false);
    total = accumulate(total, reference[top + first.x], (1.0 - fraction.x) * (1.0 - fraction.y));
    total = accumulate(total, reference[top + second.x], fraction.x * (1.0 - fraction.y));
    total = accumulate(total, reference[bottom + first.x], (1.0 - fraction.x) * fraction.y);
    total = accumulate(total, reference[bottom + second.x], fraction.x * fraction.y);
    moved[id.x] = average_bits(total);
}
