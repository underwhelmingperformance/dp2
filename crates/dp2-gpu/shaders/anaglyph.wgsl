// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A red-cyan anaglyph, as Anaglyph3dEffect in dp2-core synthesises it: each
// pixel takes red from one side and green and blue from the other, shifted by
// a disparity from normalised inverse depth. The depth bounds come from the
// bounds shader, which runs first in the same submission.

struct Settings {
    bgra: u32,
    width: u32,
    max_shift: f32,
}

@group(0) @binding(2) var<uniform> settings: Settings;

// The palette code is shared with the shaders that colour depth, and the
// anaglyph uses only its normalisation.
fn palette_stop(index: u32) -> vec3<f32> {
    return vec3<f32>(0.0);
}

fn palette_len() -> u32 {
    return 1u;
}

// Rounds half away from zero, as f32::round does for negative values too.
fn round_away(value: f32) -> i32 {
    return i32(sign(value) * floor(abs(value) + 0.5));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let width = i32(settings.width);
    let x = i32(id.x % settings.width);
    let row = id.x - u32(x);
    let t = normalised_by_bounds(depth[id.x], statistics[0], statistics[1]);
    let disparity = round_away((t - 0.5) * settings.max_shift);
    let left = u32(clamp(x + disparity, 0, width - 1));
    let right = u32(clamp(x - disparity, 0, width - 1));
    let bgra = settings.bgra != 0u;
    let red = pixel(row + left, bgra).r;
    let cyan = pixel(row + right, bgra);
    store(id.x, vec3<u32>(vec3<f32>(red, cyan.g, cyan.b)), bgra);
}
