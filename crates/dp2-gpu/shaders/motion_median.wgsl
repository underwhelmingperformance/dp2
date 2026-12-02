// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Replaces each vector of a level by the median of the three by three
// vectors around it, for each component separately, as MotionField::smoothed
// in dp2-core does.

struct Params {
    size: vec2<u32>,
    // Where the vectors to read and to write start in `fields`, counted in
    // vectors.
    source: u32,
    destination: u32,
}

@group(0) @binding(0) var<storage, read_write> fields: array<i32>;
@group(0) @binding(1) var<uniform> params: Params;

// The middle value of nine.
fn median(values: array<i32, 9>) -> i32 {
    var sorted = values;
    for (var i = 1; i < 9; i++) {
        let value = sorted[i];
        var slot = i;
        while slot > 0 && sorted[slot - 1] > value {
            sorted[slot] = sorted[slot - 1];
            slot--;
        }
        sorted[slot] = value;
    }
    return sorted[4];
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.size.x || id.y >= params.size.y {
        return;
    }
    var across: array<i32, 9>;
    var down: array<i32, 9>;
    for (var row = 0; row < 3; row++) {
        for (var column = 0; column < 3; column++) {
            let x = u32(clamp(i32(id.x) + column - 1, 0, i32(params.size.x) - 1));
            let y = u32(clamp(i32(id.y) + row - 1, 0, i32(params.size.y) - 1));
            let index = 2u * (params.source + y * params.size.x + x);
            across[row * 3 + column] = fields[index];
            down[row * 3 + column] = fields[index + 1u];
        }
    }
    let index = 2u * (params.destination + id.y * params.size.x + id.x);
    fields[index] = median(across);
    fields[index + 1u] = median(down);
}
