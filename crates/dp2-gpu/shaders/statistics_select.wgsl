// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Finds the digit that holds each query's goal, adds it to the prefix, and
// clears the histogram for the next round.

@compute @workgroup_size(1)
fn main() {
    let round = state.round;
    let bins = digit_mask(round) + 1u;
    for (var query = 0u; query < QUERIES; query++) {
        var below = 0u;
        for (var digit = 0u; digit < bins; digit++) {
            let count = atomicLoad(&state.histogram[query * BINS + digit]);
            if state.goal[query] < below + count {
                state.goal[query] -= below;
                state.prefix[query] |= digit << shift(round);
                state.mask[query] |= digit_mask(round) << shift(round);
                break;
            }
            below += count;
        }
        for (var digit = 0u; digit < BINS; digit++) {
            atomicStore(&state.histogram[query * BINS + digit], 0u);
        }
    }
    state.round = round + 1u;
}
