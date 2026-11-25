// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Finds the nearest and farthest finite, positive depths, as
// DepthMap::finite_bounds does in dp2-core. Positive finite floats order the
// same way as their bit patterns, so integer atomics find both bounds. The
// pass starts with bounds of [+inf, 0], and they stay there when no depth
// is usable.

@group(0) @binding(0) var<storage, read> depth: array<f32>;
@group(0) @binding(1) var<storage, read_write> bounds: array<atomic<u32>, 2>;

// The bit pattern of +inf. Patterns at or above it are infinite, NaN or
// negative.
const INFINITY_BITS: u32 = 0x7f800000u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&depth) {
        return;
    }
    let bits = bitcast<u32>(depth[id.x]);
    if bits == 0u || bits >= INFINITY_BITS {
        return;
    }
    atomicMin(&bounds[0], bits);
    atomicMax(&bounds[1], bits);
}
