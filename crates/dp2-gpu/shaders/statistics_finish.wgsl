// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Applies auto_subject_depth_meters's rules to the three percentiles.

@compute @workgroup_size(1)
fn main() {
    if atomicLoad(&state.all_count) == 0u {
        subject_depths[0] = 1.5;
        subject_depths[1] = 3.0;
        return;
    }
    let background = bitcast<f32>(state.prefix[0]);
    var subject = bitcast<f32>(state.prefix[1]);
    if atomicLoad(&state.centre_count) == 0u {
        subject = bitcast<f32>(state.prefix[2]);
    }
    subject_depths[0] = subject;
    subject_depths[1] = max(background, subject);
}
