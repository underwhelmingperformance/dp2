// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Depth contours, as DepthContoursEffect in dp2-core draws them: rings at
// evenly spaced normalised inverse depths, over the frame or over a dark or
// blueprint base. The depth bounds come from the bounds shader, which runs
// first in the same submission.

struct Settings {
    bgra: u32,
    // 0 is overlay, 1 lidar and 2 blueprint.
    style: u32,
    bands: f32,
}

@group(0) @binding(2) var<uniform> settings: Settings;

// The palette code is shared with the shaders that colour depth, and the
// contours use only its normalisation.
fn palette_stop(index: u32) -> vec3<f32> {
    return vec3<f32>(0.0);
}

fn palette_len() -> u32 {
    return 1u;
}

fn bytes(value: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(value);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let t = normalised_by_bounds(depth[id.x], statistics[0], statistics[1]);
    let phase = fract(t * settings.bands);
    let distance = min(phase, 1.0 - phase);
    let line = 1.0 - smooth_step(0.03, 0.11, distance);
    let bgra = settings.bgra != 0u;
    let source = pixel(id.x, bgra);
    let luma = 0.2126 * source.r + 0.7152 * source.g + 0.0722 * source.b;
    var colour: vec3<u32>;
    switch settings.style {
        case 1u: {
            let base = vec3<f32>(
                f32(round_byte(8.0 + luma * 0.08)),
                f32(round_byte(16.0 + luma * 0.16)),
                f32(round_byte(22.0 + luma * 0.22)),
            );
            let ring = lerp_rgb(vec3<f32>(16.0, 170.0, 220.0), vec3<f32>(110.0, 255.0, 210.0), t);
            colour = lerp_rgb(base, bytes(ring), line);
        }
        case 2u: {
            let base = vec3<f32>(
                f32(round_byte(14.0 + luma * 0.12)),
                f32(round_byte(52.0 + luma * 0.24)),
                f32(round_byte(122.0 + luma * 0.34)),
            );
            colour = lerp_rgb(base, vec3<f32>(235.0, 246.0, 255.0), line * 0.92);
        }
        default: {
            let ring = lerp_rgb(vec3<f32>(0.0, 210.0, 255.0), vec3<f32>(255.0, 196.0, 64.0), t);
            colour = lerp_rgb(source, bytes(ring), line * 0.85);
        }
    }
    store(id.x, colour, bgra);
}
