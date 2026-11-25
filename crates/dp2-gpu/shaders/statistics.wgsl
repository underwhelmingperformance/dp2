// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared by the subject-depth shaders, which find the depths that
// auto_subject_depth_meters in dp2-core finds: the 35th percentile of the
// usable depths in the centre of the frame (the subject), the 80th
// percentile of all usable depths (the background), and the 30th percentile
// of all usable depths, which replaces the subject when the centre has no
// usable depth. Each percentile is the element at index
// round((count - 1) * fraction), as select_percentile picks it.
//
// Positive finite floats order the same way as their bit patterns, so a radix
// select over the bits finds each element exactly in three rounds of 11, 11
// and 10 bits, from the most significant bits down. build.rs puts this file
// in front of each subject-depth shader.

struct Region {
    width: u32,
    height: u32,
    // The centre region, from x0 to x1 and y0 to y1, end exclusive.
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
}

// The queries: 0 is the background, 1 the subject and 2 the fallback subject.
const QUERIES: u32 = 3u;
const BINS: u32 = 2048u;

struct State {
    all_count: atomic<u32>,
    centre_count: atomic<u32>,
    round: u32,
    goal: array<u32, 3>,
    prefix: array<u32, 3>,
    mask: array<u32, 3>,
    histogram: array<atomic<u32>, 6144>,
}

@group(0) @binding(0) var<storage, read> depth: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: State;
@group(0) @binding(2) var<uniform> region: Region;
// The subject depth, then the background depth, in metres.
@group(0) @binding(3) var<storage, read_write> subject_depths: array<f32, 2>;

const INFINITY_BITS: u32 = 0x7f800000u;

fn usable_bits(bits: u32) -> bool {
    return bits != 0u && bits < INFINITY_BITS;
}

fn in_centre(index: u32) -> bool {
    let x = index % region.width;
    let y = index / region.width;
    return x >= region.x0 && x < region.x1 && y >= region.y0 && y < region.y1;
}

// The shift and width of round r's digit.
fn shift(round: u32) -> u32 {
    return select(select(0u, 10u, round == 1u), 21u, round == 0u);
}

fn digit_mask(round: u32) -> u32 {
    return select(0x7ffu, 0x3ffu, round == 2u);
}
