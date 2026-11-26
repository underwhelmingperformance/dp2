// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Background blur, as BackgroundBlurEffect in dp2-core applies it: the
// blurred frame shows behind a feathered depth cutoff. The blur and the
// subject and background depths come from earlier shaders in the same
// submission.

struct Settings {
    bgra: u32,
    manual: u32,
    threshold: f32,
}

@group(0) @binding(2) var<uniform> settings: Settings;
@group(0) @binding(5) var<storage, read> blurred: array<u32>;

fn blurred_pixel(index: u32, bgra: bool) -> vec3<f32> {
    let packed = blurred[index];
    let bytes = vec3<u32>(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
    return vec3<f32>(select(bytes, bytes.zyx, bgra));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&output) {
        return;
    }
    let edges = cutoff_and_feather(settings.manual != 0u, settings.threshold);
    let alpha = smooth_step(edges.x - edges.y, edges.x + edges.y, depth[id.x]);
    let bgra = settings.bgra != 0u;
    store(id.x, lerp_rgb(pixel(id.x, bgra), blurred_pixel(id.x, bgra), alpha), bgra);
}
