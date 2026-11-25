// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Works out each query's goal index, as select_percentile does.

fn target_index(count: u32, fraction: f32) -> u32 {
    let last = max(count, 1u) - 1u;
    // f32::round rounds half away from zero, and the product is never
    // negative.
    return min(u32(floor(f32(last) * fraction + 0.5)), last);
}

@compute @workgroup_size(1)
fn main() {
    let all = atomicLoad(&state.all_count);
    let centre = atomicLoad(&state.centre_count);
    state.goal[0] = target_index(all, 0.80);
    state.goal[1] = target_index(centre, 0.35);
    state.goal[2] = target_index(all, 0.30);
    state.round = 0u;
}
