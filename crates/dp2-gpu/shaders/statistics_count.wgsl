// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Counts the usable depths in the whole frame and in its centre.

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&depth) {
        return;
    }
    if !usable_bits(bitcast<u32>(depth[id.x])) {
        return;
    }
    atomicAdd(&state.all_count, 1u);
    if in_centre(id.x) {
        atomicAdd(&state.centre_count, 1u);
    }
}
