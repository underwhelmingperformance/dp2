// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Portrait bokeh, as DepthOfFieldEffect in dp2-core applies it: a circle of
// confusion from the difference between inverse depth and inverse focus depth
// mixes the sharp frame, a soft blur and a strong blur. The blurs and the
// subject and background depths come from earlier shaders in the same
// submission.

struct Settings {
    bgra: u32,
    has_focus: u32,
    focus: f32,
}

@group(0) @binding(2) var<uniform> settings: Settings;
@group(0) @binding(5) var<storage, read> soft: array<u32>;
@group(0) @binding(6) var<storage, read> strong: array<u32>;

fn unpack(packed: u32, bgra: bool) -> vec3<f32> {
    let bytes = vec3<u32>(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
    return vec3<f32>(select(bytes, bytes.zyx, bgra));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    var focus = subject_depth();
    if settings.has_focus != 0u {
        focus = settings.focus;
    }
    focus = max(focus, 0.05);
    let inverse_focus = 1.0 / focus;
    let inverse_background = 1.0 / max(background_depth(), focus * 1.35);
    let inverse_span = max(abs(inverse_focus - inverse_background), 0.15);
    let value = depth[id.x];
    var coc = 1.0;
    if usable(value) {
        coc = smooth_step(inverse_span * 0.14, inverse_span * 0.95, abs(1.0 / value - inverse_focus));
    }
    let bgra = settings.bgra != 0u;
    let sharp = pixel(id.x, bgra);
    let soft_pixel = unpack(soft[id.x], bgra);
    let strong_pixel = unpack(strong[id.x], bgra);
    var colour: vec3<u32>;
    if coc <= 0.5 {
        colour = lerp_rgb(sharp, soft_pixel, coc * 2.0);
    } else {
        colour = lerp_rgb(soft_pixel, strong_pixel, (coc - 0.5) * 2.0);
    }
    store(id.x, colour, bgra);
}
