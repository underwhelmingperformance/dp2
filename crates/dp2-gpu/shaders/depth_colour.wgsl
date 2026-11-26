// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Colours a depth map as the depth-map effect in dp2-core does: normalised
// inverse depth, optionally inverted, then sampled from the palette. Each
// pixel is written as RGBA or BGRA bytes packed into a u32.

struct Settings {
    stops: array<vec4<f32>, 9>,
    stop_count: u32,
    invert: u32,
    // When set, inverse_min and inverse_max come from the configured range.
    // Otherwise they come from the bounds pass.
    has_range: u32,
    inverse_min: f32,
    inverse_max: f32,
    // When set, the output is BGRA. Otherwise it is RGBA.
    bgra: u32,
}

@group(0) @binding(0) var<storage, read> depth: array<f32>;
@group(0) @binding(1) var<storage, read_write> bounds: array<u32, 2>;
@group(0) @binding(2) var<uniform> settings: Settings;
@group(0) @binding(3) var<storage, read_write> colours: array<u32>;

const INFINITY_BITS: u32 = 0x7f800000u;

fn usable(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return bits != 0u && bits < INFINITY_BITS;
}

fn palette_stop(index: u32) -> vec3<f32> {
    return settings.stops[index].rgb;
}

fn palette_len() -> u32 {
    return settings.stop_count;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&colours) {
        return;
    }
    let value = depth[id.x];
    var position = normalised_by_bounds(value, bounds[0], bounds[1]);
    if settings.has_range != 0u {
        position = normalised_between(value, settings.inverse_min, settings.inverse_max);
    }
    let colour = sample_palette(select(position, 1.0 - position, settings.invert != 0u));
    var rgb = colour.rgb;
    if settings.bgra != 0u {
        rgb = colour.bgr;
    }
    colours[id.x] = rgb.r | (rgb.g << 8u) | (rgb.b << 16u) | (255u << 24u);
}
