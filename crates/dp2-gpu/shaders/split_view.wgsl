// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Split view, as SplitViewEffect in dp2-core draws it: the original video on
// the left, a white divider, and the colour-mapped depth on the right. The
// depth bounds come from the bounds shader, which runs first in the same
// submission.

struct Settings {
    bgra: u32,
    width: u32,
    stop_count: u32,
    stops: array<vec4<f32>, 9>,
}

@group(0) @binding(2) var<uniform> settings: Settings;

fn palette_stop(index: u32) -> vec3<f32> {
    return settings.stops[index].rgb;
}

fn palette_len() -> u32 {
    return settings.stop_count;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let bgra = settings.bgra != 0u;
    let x = id.x % settings.width;
    let split = settings.width / 2u;
    let divider_start = select(split, split - 1u, settings.width >= 4u);
    if x < divider_start {
        store(id.x, vec3<u32>(pixel(id.x, bgra)), bgra);
        return;
    }
    if x <= split {
        store(id.x, vec3<u32>(245u, 248u, 255u), bgra);
        return;
    }
    let position = normalised_by_bounds(depth[id.x], statistics[0], statistics[1]);
    store(id.x, sample_palette(position), bgra);
}
