// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Exponential atmospheric fog, as DepthFogEffect in dp2-core applies it. The
// subject and background depths come from the subject-depth shaders, which
// run first in the same submission.

struct Settings {
    bgra: u32,
    strength: f32,
    fog: vec4<f32>,
}

@group(0) @binding(2) var<uniform> settings: Settings;
// The subject depth, then the background depth, in metres.
@group(0) @binding(4) var<storage, read> subject_depths: array<f32, 2>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let subject = subject_depths[0];
    let span = max(max(subject_depths[1] - subject, subject * 0.35), 0.1);
    let value = depth[id.x];
    var factor = 0.95;
    if usable(value) {
        let relative = max((value - subject * 1.05) / span, 0.0);
        factor = 1.0 - exp(-settings.strength * relative);
    }
    let bgra = settings.bgra != 0u;
    store(id.x, lerp_rgb(pixel(id.x, bgra), settings.fog.rgb, clamp(factor, 0.0, 0.96)), bgra);
}
