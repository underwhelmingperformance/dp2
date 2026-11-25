// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Resampling shared by the preprocessing shaders. build.rs puts this file in
// front of each of them. The arithmetic follows frame_to_nchw_f32 in
// dp2-depth step by step: bilinear interpolation with half-pixel centres,
// then division by 255.

struct Sizes {
    source: vec2<u32>,
    destination: vec2<u32>,
}

struct Axis {
    first: u32,
    second: u32,
    fraction: f32,
}

// The source samples for one output index along an axis, with half-pixel
// centres.
fn axis(index: u32, source: u32, destination: u32) -> Axis {
    if source <= 1u {
        return Axis(0u, 0u, 0.0);
    }
    let coordinate = (f32(index) + 0.5) * f32(source) / f32(destination) - 0.5;
    let clamped = clamp(coordinate, 0.0, f32(source - 1u));
    let first = u32(floor(clamped));
    let second = min(first + 1u, source - 1u);
    return Axis(first, second, clamp(clamped - f32(first), 0.0, 1.0));
}

fn lerp(start: vec3<f32>, end: vec3<f32>, fraction: f32) -> vec3<f32> {
    return start + (end - start) * fraction;
}

// Interpolates the four source pixels around output pixel `id` and stores
// the result in the tensor's three planes.
fn resample(id: vec2<u32>, source: vec2<u32>, destination: vec2<u32>) -> vec3<f32> {
    let across = axis(id.x, source.x, destination.x);
    let down = axis(id.y, source.y, destination.y);
    let top = lerp(rgb(across.first, down.first), rgb(across.second, down.first), across.fraction);
    let bottom = lerp(rgb(across.first, down.second), rgb(across.second, down.second), across.fraction);
    return lerp(top, bottom, down.fraction) / 255.0;
}
