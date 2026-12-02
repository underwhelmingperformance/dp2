// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Finds, for each sample of one pyramid level of the current frame, where
// that part of the scene was in the reference frame, as best_vector in
// dp2-core does. The search looks around the vector that the coarser level
// found, in the same order of candidates, so both give the same vectors.

struct Params {
    size: vec2<u32>,
    // The size of the coarser level, or zero on the coarsest level.
    coarser: vec2<u32>,
    // Where this level of the current and of the reference frame starts in
    // `pyramids`.
    now: u32,
    then: u32,
    // Where the coarser level's vectors and this level's vectors start in
    // `fields`, counted in vectors.
    coarser_field: u32,
    field: u32,
    // How far, in samples, the search looks around the predicted vector.
    search: i32,
}

@group(0) @binding(0) var<storage, read> pyramids: array<u32>;
@group(0) @binding(1) var<storage, read_write> fields: array<i32>;
@group(0) @binding(2) var<uniform> params: Params;

// The radius of the window that two positions are compared over, and what
// each sample of distance from the predicted vector adds to a candidate's
// cost. dp2-core has the same values as WINDOW and DISTANCE_PENALTY.
const WINDOW: i32 = 2;
const DISTANCE_PENALTY: u32 = 16u;

// The sample at a position of a level, or the nearest sample for a position
// outside the level.
fn at(offset: u32, x: i32, y: i32) -> i32 {
    let column = u32(clamp(x, 0, i32(params.size.x) - 1));
    let row = u32(clamp(y, 0, i32(params.size.y) - 1));
    return i32(pyramids[offset + row * params.size.x + column]);
}

// The sum of absolute differences between the window around a position in
// the current frame and the window that `vector` points to in the reference
// frame.
fn difference(x: i32, y: i32, vector: vec2<i32>) -> u32 {
    var sum = 0u;
    for (var row = -WINDOW; row <= WINDOW; row++) {
        for (var column = -WINDOW; column <= WINDOW; column++) {
            let here = at(params.now, x + column, y + row);
            let there = at(params.then, x + column + vector.x, y + row + vector.y);
            sum += u32(abs(here - there));
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.size.x || id.y >= params.size.y {
        return;
    }
    var predicted = vec2<i32>(0);
    if params.coarser.x != 0u {
        let column = min(id.x / 2u, params.coarser.x - 1u);
        let row = min(id.y / 2u, params.coarser.y - 1u);
        let index = 2u * (params.coarser_field + row * params.coarser.x + column);
        predicted = 2 * vec2<i32>(fields[index], fields[index + 1u]);
    }

    let x = i32(id.x);
    let y = i32(id.y);
    var best = predicted;
    var best_cost = difference(x, y, predicted);
    for (var dy = -params.search; dy <= params.search; dy++) {
        for (var dx = -params.search; dx <= params.search; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let candidate = predicted + vec2<i32>(dx, dy);
            let cost = difference(x, y, candidate) + DISTANCE_PENALTY * u32(abs(dx) + abs(dy));
            if cost < best_cost {
                best = candidate;
                best_cost = cost;
            }
        }
    }

    let index = 2u * (params.field + id.y * params.size.x + id.x);
    fields[index] = best.x;
    fields[index + 1u] = best.y;
}
