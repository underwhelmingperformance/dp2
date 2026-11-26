// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Depth relighting, as DepthRelightEffect in dp2-core applies it: surface
// normals from the gradient of normalised inverse depth, then virtual
// lighting. The depth bounds come from the bounds shader, which runs first in
// the same submission.

struct Settings {
    bgra: u32,
    width: u32,
    height: u32,
    // 0 is studio, 1 warm rim, 2 neon and 3 noir.
    preset: u32,
}

@group(0) @binding(2) var<uniform> settings: Settings;

// The palette code is shared with the shaders that colour depth, and relight
// uses only its normalisation.
fn palette_stop(index: u32) -> vec3<f32> {
    return vec3<f32>(0.0);
}

fn palette_len() -> u32 {
    return 1u;
}

fn normalised_at(x: u32, y: u32) -> f32 {
    return normalised_by_bounds(depth[y * settings.width + x], statistics[0], statistics[1]);
}

fn byte(value: f32) -> u32 {
    return round_byte(value);
}

// RelightPreset::shade.
fn shade(rgb: vec3<f32>, normal: vec3<f32>, depth_t: f32) -> vec3<u32> {
    let fg_boost = 0.42 + 0.68 * depth_t;
    let flat_part = 1.0 - clamp(normal.z, 0.0, 1.0);
    let rim = flat_part * flat_part;
    switch settings.preset {
        case 0u: {
            let key = max(dot(normal, vec3<f32>(-0.55, -0.55, 0.63)), 0.0);
            let gain = (0.45 + 0.95 * key + 0.25 * rim) * fg_boost;
            return vec3<u32>(byte(rgb.r * gain), byte(rgb.g * gain), byte(rgb.b * gain * 0.98));
        }
        case 1u: {
            let key = max(dot(normal, vec3<f32>(0.60, -0.50, 0.62)), 0.0);
            let base = (0.38 + 0.80 * key) * fg_boost;
            let glow = rim * 120.0 * (0.4 + 0.6 * depth_t);
            return vec3<u32>(
                byte(rgb.r * base * 1.08 + glow),
                byte(rgb.g * base * 0.96 + glow * 0.62),
                byte(rgb.b * base * 0.84 + glow * 0.18),
            );
        }
        case 3u: {
            let luma = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
            let key = max(dot(normal, vec3<f32>(-0.65, -0.45, 0.61)), 0.0);
            return vec3<u32>(byte(luma * (0.22 + 1.35 * key + 0.45 * rim) * fg_boost));
        }
        default: {
            let left = max(dot(normal, vec3<f32>(-0.82, -0.25, 0.52)), 0.0);
            let right = max(dot(normal, vec3<f32>(0.82, 0.20, 0.54)), 0.0);
            let base = 0.28 * fg_boost;
            return vec3<u32>(
                byte(rgb.r * base + left * 185.0 + right * 20.0 + rim * 65.0),
                byte(rgb.g * base + left * 28.0 + right * 175.0 + rim * 50.0),
                byte(rgb.b * base + left * 165.0 + right * 205.0 + rim * 95.0),
            );
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let x = id.x % settings.width;
    let y = id.x / settings.width;
    let left = select(x - 1u, 0u, x == 0u);
    let right = min(x + 1u, settings.width - 1u);
    let up = select(y - 1u, 0u, y == 0u);
    let down = min(y + 1u, settings.height - 1u);
    let gradient_scale = 26.0;
    let dx = (normalised_at(right, y) - normalised_at(left, y)) * gradient_scale;
    let dy = (normalised_at(x, down) - normalised_at(x, up)) * gradient_scale;
    let unnormalised = vec3<f32>(-dx, -dy, 1.0);
    let normal = unnormalised * (1.0 / sqrt(dot(unnormalised, unnormalised)));
    let bgra = settings.bgra != 0u;
    store(id.x, shade(pixel(id.x, bgra), normal, normalised_at(x, y)), bgra);
}
