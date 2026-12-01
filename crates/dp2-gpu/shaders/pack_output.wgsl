// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

struct Parameters {
    pixels: u32,
    words: u32,
    swap_red_blue: u32,
    packed_24bit: u32,
}

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform> params: Parameters;

fn rgb(index: u32) -> u32 {
    if index >= params.pixels {
        return 0u;
    }
    let pixel = source[index] & 0x00ffffffu;
    if params.swap_red_blue == 0u {
        return pixel;
    }
    return ((pixel & 0xffu) << 16u) | (pixel & 0xff00u) | (pixel >> 16u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let block = id.x + id.y * groups.x * 64u;
    let first = block * 4u;
    if first >= params.pixels {
        return;
    }
    if params.packed_24bit == 0u {
        for (var i = first; i < min(first + 4u, params.pixels); i += 1u) {
            output[i] = rgb(i) | 0xff000000u;
        }
        return;
    }

    // Four 24-bit pixels fill three words. Each invocation owns all three.
    let a = rgb(first);
    let b = rgb(first + 1u);
    let c = rgb(first + 2u);
    let d = rgb(first + 3u);
    let word = block * 3u;
    output[word] = a | (b << 24u);
    if word + 1u < params.words {
        output[word + 1u] = (b >> 8u) | (c << 16u);
    }
    if word + 2u < params.words {
        output[word + 2u] = (c >> 16u) | (d << 8u);
    }
}
