// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Background replacement, as BackgroundReplaceEffect in dp2-core applies it:
// the background behind a feathered depth cutoff becomes a solid colour or a
// gradient.

struct Settings {
    bgra: u32,
    gradient: u32,
    manual: u32,
    threshold: f32,
    width: u32,
    height: u32,
    solid: vec4<f32>,
}

@group(0) @binding(2) var<uniform> settings: Settings;

// BackdropStyle::sample.
fn backdrop(x: f32, y: f32) -> vec3<f32> {
    if settings.gradient == 0u {
        return settings.solid.rgb;
    }
    let top = vec3<f32>(24.0, 34.0, 68.0);
    let middle = vec3<f32>(98.0, 46.0, 102.0);
    let bottom = vec3<f32>(219.0, 128.0, 72.0);
    let blend = clamp(y * 0.85 + x * 0.15, 0.0, 1.0);
    if blend < 0.55 {
        return vec3<f32>(lerp_rgb(top, middle, blend / 0.55));
    }
    return vec3<f32>(lerp_rgb(middle, bottom, (blend - 0.55) / 0.45));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    // The pixel's position from 0 to 1 across and down the frame.
    let x = f32(id.x % settings.width) / f32(max(settings.width, 2u) - 1u);
    let y = f32(id.x / settings.width) / f32(max(settings.height, 2u) - 1u);
    let edges = cutoff_and_feather(settings.manual != 0u, settings.threshold);
    let alpha = smooth_step(edges.x - edges.y, edges.x + edges.y, depth[id.x]);
    let bgra = settings.bgra != 0u;
    store(id.x, lerp_rgb(pixel(id.x, bgra), backdrop(x, y), alpha), bgra);
}
