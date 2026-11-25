// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Counts the current round's digits of the depths that match each query's
// prefix so far.

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&depth) {
        return;
    }
    let bits = bitcast<u32>(depth[id.x]);
    if !usable_bits(bits) {
        return;
    }
    let round = state.round;
    let digit = (bits >> shift(round)) & digit_mask(round);
    let centre = in_centre(id.x);
    for (var query = 0u; query < QUERIES; query++) {
        if query == 1u && !centre {
            continue;
        }
        if (bits & state.mask[query]) == state.prefix[query] {
            atomicAdd(&state.histogram[query * BINS + digit], 1u);
        }
    }
}
