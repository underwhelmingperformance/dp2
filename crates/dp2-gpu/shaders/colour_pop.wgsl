// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Colour pop, as ColourPopEffect in dp2-core applies it: the subject keeps
// its colour, and the background changes style behind a feathered depth
// cutoff. Without a manual threshold, the cutoff comes from the subject and
// background depths that the subject-depth shaders find first in the same
// submission, as resolve_cutoff_and_feather computes it.

struct Settings {
    bgra: u32,
    // 0 is monochrome, 1 sepia and 2 dimmed.
    style: u32,
    manual: u32,
    threshold: f32,
}

@group(0) @binding(2) var<uniform> settings: Settings;
// The subject depth, then the background depth, in metres.
@group(0) @binding(4) var<storage, read> subject_depths: array<f32, 2>;

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & INFINITY_BITS) != INFINITY_BITS;
}

// The CPU effects' smoothstep, which treats a non-finite depth as background.
fn smooth_step(edge0: f32, edge1: f32, x: f32) -> f32 {
    if !finite(x) {
        return 1.0;
    }
    let width = max(edge1 - edge0, 1e-5);
    let t = clamp((x - edge0) / width, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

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
    var cutoff = settings.threshold;
    var feather = clamp(settings.threshold * 0.14, 0.05, 0.45);
    if settings.manual == 0u {
        let subject = subject_depths[0];
        let span = max(max(subject_depths[1] - subject, subject * 0.25), 0.05);
        cutoff = subject + span * 0.40;
        feather = max(span * 0.28, 0.03);
    }
    let alpha = smooth_step(cutoff - feather, cutoff + feather, depth[id.x]);
    let bgra = settings.bgra != 0u;
    let foreground = pixel(id.x, bgra);
    store(id.x, lerp_rgb(foreground, background(foreground), alpha), bgra);
}
