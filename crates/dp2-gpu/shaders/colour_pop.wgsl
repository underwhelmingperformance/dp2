// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Colour pop, as ColourPopEffect in dp2-core applies it: the subject keeps
// its colour, and the background changes style behind a feathered depth
// cutoff.

struct Settings {
    bgra: u32,
    // 0 is monochrome, 1 sepia and 2 dimmed.
    style: u32,
    manual: u32,
    threshold: f32,
}

@group(0) @binding(2) var<uniform> settings: Settings;

fn byte(value: f32) -> f32 {
    return f32(round_byte(value));
}

// ColourPopStyle::transform.
fn background(rgb: vec3<f32>) -> vec3<f32> {
    let luma = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
    switch settings.style {
        case 1u: {
            return vec3<f32>(
                byte(min(luma * 1.08 + 18.0, 255.0)),
                byte(min(luma * 0.90 + 8.0, 255.0)),
                byte(luma * 0.68),
            );
        }
        case 2u: {
            return vec3<f32>(
                byte(rgb.r * 0.28 + luma * 0.10),
                byte(rgb.g * 0.28 + luma * 0.10),
                byte(rgb.b * 0.32 + luma * 0.12),
            );
        }
        default: {
            return vec3<f32>(byte(clamp((luma - 128.0) * 1.15 + 128.0, 0.0, 255.0)));
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let edges = cutoff_and_feather(settings.manual != 0u, settings.threshold);
    let alpha = smooth_step(edges.x - edges.y, edges.x + edges.y, depth[id.x]);
    let bgra = settings.bgra != 0u;
    let foreground = pixel(id.x, bgra);
    store(id.x, lerp_rgb(foreground, background(foreground), alpha), bgra);
}
