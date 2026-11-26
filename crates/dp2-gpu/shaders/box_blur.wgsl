// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// One pass of the box blur in dp2-core (box_blur_rgb8), which runs a
// horizontal and a vertical pass twice. Each output is the rounded average
// of the 2r + 1 samples around it, with positions clamped to the frame, in
// integer arithmetic as the CPU's sliding window computes it. Pixels are
// four bytes packed into a u32, and each channel blurs independently, so the
// pass works for RGBA and BGRA alike. build.rs puts this file in front of the
// horizontal and vertical shaders.

struct Blur {
    width: u32,
    height: u32,
    radius: u32,
}

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination: array<u32>;
@group(0) @binding(2) var<uniform> blur: Blur;

fn channels(packed: u32) -> vec3<u32> {
    return vec3<u32>(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
}

fn blur_at(index: u32, horizontal: bool) {
    let count = blur.width * blur.height;
    if index >= count {
        return;
    }
    let x = i32(index % blur.width);
    let y = i32(index / blur.width);
    let radius = i32(blur.radius);
    var sum = vec3<u32>(0u);
    for (var offset = -radius; offset <= radius; offset++) {
        var sample = 0u;
        if horizontal {
            let column = u32(clamp(x + offset, 0, i32(blur.width) - 1));
            sample = u32(y) * blur.width + column;
        } else {
            let row = u32(clamp(y + offset, 0, i32(blur.height) - 1));
            sample = row * blur.width + u32(x);
        }
        sum += channels(source[sample]);
    }
    let window = 2u * blur.radius + 1u;
    let average = (sum + vec3<u32>(window / 2u)) / window;
    destination[index] = average.x | (average.y << 8u) | (average.z << 16u) | (255u << 24u);
}
