// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Resampling shared by the preprocessing shaders. build.rs puts this file in
// front of each of them. The arithmetic follows frame_to_nchw_f32 in
// dp2-depth: along an axis that shrinks, an output sample is the mean of the
// source samples that it covers, and along any other axis the two nearest
// source samples are interpolated with half-pixel centres. The result is
// divided by 255.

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

struct Span {
    first: u32,
    last: u32,
}

// The source samples that output sample `index` reads along an axis. Along
// an axis that shrinks, the positions are whole numbers in units of one
// source sample divided by `destination`, as in AxisWeights in dp2-depth.
fn span(index: u32, source: u32, destination: u32) -> Span {
    if source > destination {
        let start = index * source;
        return Span(start / destination, (start + source - 1u) / destination);
    }
    let samples = axis(index, source, destination);
    return Span(samples.first, samples.second);
}

// The weight of source sample `position` in output sample `index`. Along an
// axis that shrinks, it is the part of the output sample that the source
// sample covers.
fn weight(position: u32, index: u32, source: u32, destination: u32) -> f32 {
    if source > destination {
        let start = index * source;
        let covered = min(start + source, (position + 1u) * destination)
            - max(start, position * destination);
        return f32(covered) / f32(source);
    }
    let samples = axis(index, source, destination);
    if samples.first == samples.second {
        return 1.0;
    }
    if position == samples.first {
        return 1.0 - samples.fraction;
    }
    return samples.fraction;
}

// The weighted sum of the source pixels that output pixel `id` reads.
fn resample(id: vec2<u32>, source: vec2<u32>, destination: vec2<u32>) -> vec3<f32> {
    let across = span(id.x, source.x, destination.x);
    let down = span(id.y, source.y, destination.y);
    var sum = vec3<f32>(0.0);
    for (var y = down.first; y <= down.last; y++) {
        var row = vec3<f32>(0.0);
        for (var x = across.first; x <= across.last; x++) {
            row += rgb(x, y) * weight(x, id.x, source.x, destination.x);
        }
        sum += row * weight(y, id.y, source.y, destination.y);
    }
    return sum / 255.0;
}
