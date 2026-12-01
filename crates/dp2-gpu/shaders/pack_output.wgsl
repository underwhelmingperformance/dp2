// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

struct Parameters {
    width: u32,
    rows: u32,
    stride_words: u32,
    swap_red_blue: u32,
    packed_24bit: u32,
}

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform> params: Parameters;

fn pixel_in_row(row: u32, x: u32) -> u32 {
    if x >= params.width {
        return 0u;
    }
    let pixel = source[row * params.width + x];
    if params.swap_red_blue == 0u {
        return pixel;
    }
    return ((pixel & 0xffu) << 16u) | (pixel & 0xff00u) | ((pixel >> 16u) & 0xffu) | 0xff000000u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let block = id.x + id.y * groups.x * 64u;
    let blocks_per_row = (params.width + 3u) / 4u;
    let row = block / blocks_per_row;
    if row >= params.rows {
        return;
    }
    let block_in_row = block % blocks_per_row;
    let first = block_in_row * 4u;
    let row_start = row * params.stride_words;
    if params.packed_24bit == 0u {
        for (var x = first; x < min(first + 4u, params.width); x += 1u) {
            output[row_start + x] = pixel_in_row(row, x);
        }
        return;
    }

    // Four 24-bit pixels fill three words. Each invocation owns all three.
    let a = pixel_in_row(row, first) & 0x00ffffffu;
    let b = pixel_in_row(row, first + 1u) & 0x00ffffffu;
    let c = pixel_in_row(row, first + 2u) & 0x00ffffffu;
    let d = pixel_in_row(row, first + 3u) & 0x00ffffffu;
    let word = row_start + block_in_row * 3u;
    output[word] = a | (b << 24u);
    if first + 1u < params.width {
        output[word + 1u] = (b >> 8u) | (c << 16u);
    }
    if first + 2u < params.width {
        output[word + 2u] = (c >> 16u) | (d << 8u);
    }
}
