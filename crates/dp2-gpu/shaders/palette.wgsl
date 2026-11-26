// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Normalised inverse depth and palette sampling, as
// DepthMap::normalised_inverse_depth and Colormap::sample in dp2-core compute
// them. build.rs puts this file in front of the shaders that colour depth.
// Each of them defines palette_stop and palette_len, and defines or includes
// usable and INFINITY_BITS.

const EPSILON: f32 = 1.1920929e-7;

// Normalised inverse depth between the inverse depths of the far and near
// ends.
fn normalised_between(value: f32, inverse_min: f32, inverse_max: f32) -> f32 {
    let span = inverse_max - inverse_min;
    if span <= EPSILON {
        return select(0.0, 0.5, usable(value));
    }
    if !usable(value) {
        return 0.0;
    }
    return clamp((1.0 / value - inverse_min) / span, 0.0, 1.0);
}

// Normalised inverse depth between the nearest and farthest usable depths,
// as the bounds shader finds them. The nearest is +inf when no depth is
// usable.
fn normalised_by_bounds(value: f32, nearest: u32, farthest: u32) -> f32 {
    if nearest == INFINITY_BITS {
        return 0.0;
    }
    return normalised_between(value, 1.0 / bitcast<f32>(farthest), 1.0 / bitcast<f32>(nearest));
}

// Rounds half away from zero, as f32::round does.
fn palette_byte(value: f32) -> u32 {
    return u32(floor(clamp(value, 0.0, 1.0) * 255.0 + 0.5));
}

fn sample_palette(position: f32) -> vec3<u32> {
    let last = palette_len() - 1u;
    let scaled = position * f32(last);
    let lower = min(u32(floor(scaled)), last);
    let upper = min(lower + 1u, last);
    let fraction = clamp(scaled - f32(lower), 0.0, 1.0);
    let start = palette_stop(lower);
    let end = palette_stop(upper);
    let colour = start + (end - start) * fraction;
    return vec3<u32>(palette_byte(colour.r), palette_byte(colour.g), palette_byte(colour.b));
}
