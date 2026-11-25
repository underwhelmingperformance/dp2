// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Colours a depth map as the depth-map effect in dp2-core does: normalised
// inverse depth (DepthMap::normalised_inverse_depth), optionally inverted,
// then sampled from the palette's stops (Colormap::sample). Each pixel is
// written as RGBA bytes packed into a u32.

struct Settings {
    stops: array<vec4<f32>, 9>,
    stop_count: u32,
    invert: u32,
    // When set, inverse_min and inverse_max come from the configured range.
    // Otherwise they come from the bounds pass.
    has_range: u32,
    inverse_min: f32,
    inverse_max: f32,
}

@group(0) @binding(0) var<storage, read> depth: array<f32>;
@group(0) @binding(1) var<storage, read_write> bounds: array<u32, 2>;
@group(0) @binding(2) var<uniform> settings: Settings;
@group(0) @binding(3) var<storage, read_write> colours: array<u32>;

const INFINITY_BITS: u32 = 0x7f800000u;
const EPSILON: f32 = 1.1920929e-7;

fn usable(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return bits != 0u && bits < INFINITY_BITS;
}

fn normalised(value: f32) -> f32 {
    var inverse_min = settings.inverse_min;
    var inverse_max = settings.inverse_max;
    if settings.has_range == 0u {
        if bounds[0] == INFINITY_BITS {
            return 0.0;
        }
        inverse_min = 1.0 / bitcast<f32>(bounds[1]);
        inverse_max = 1.0 / bitcast<f32>(bounds[0]);
    }
    let span = inverse_max - inverse_min;
    if span <= EPSILON {
        return select(0.0, 0.5, usable(value));
    }
    if !usable(value) {
        return 0.0;
    }
    return clamp((1.0 / value - inverse_min) / span, 0.0, 1.0);
}

// Rounds half away from zero, as f32::round does.
fn byte(value: f32) -> u32 {
    return u32(floor(clamp(value, 0.0, 1.0) * 255.0 + 0.5));
}

fn sample(position: f32) -> vec3<u32> {
    let last = settings.stop_count - 1u;
    let scaled = position * f32(last);
    let lower = min(u32(floor(scaled)), last);
    let upper = min(lower + 1u, last);
    let fraction = clamp(scaled - f32(lower), 0.0, 1.0);
    let start = settings.stops[lower].rgb;
    let end = settings.stops[upper].rgb;
    let colour = start + (end - start) * fraction;
    return vec3<u32>(byte(colour.r), byte(colour.g), byte(colour.b));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&colours) {
        return;
    }
    let value = normalised(depth[id.x]);
    let colour = sample(select(value, 1.0 - value, settings.invert != 0u));
    colours[id.x] = colour.r | (colour.g << 8u) | (colour.b << 16u) | (255u << 24u);
}
