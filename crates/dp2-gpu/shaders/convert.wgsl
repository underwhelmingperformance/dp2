// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Converts a captured buffer into packed RGBA, as CpuImporter in dp2-core
// does, with the same integer arithmetic for YUV.

struct Settings {
    width: u32,
    height: u32,
    // The length of a row of the first plane in bytes.
    stride: u32,
    // 0 RGBA, 1 RGBx, 2 BGRA, 3 BGRx, 4 RGB, 5 BGR, 6 YUY2, 7 I420, 8 NV12.
    format: u32,
    // Where the frame starts in the source buffer, in bytes.
    offset: u32,
    // The length of a row of the chroma planes of NV12 and I420.
    chroma_stride: u32,
    // Matches YuvEncoding in importer.rs.
    yuv_encoding: u32,
}

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> settings: Settings;
@group(0) @binding(2) var<storage, read_write> pixels: array<u32>;

fn byte_at(frame_index: u32) -> u32 {
    let index = settings.offset + frame_index;
    return (source[index / 4u] >> ((index % 4u) * 8u)) & 0xffu;
}

fn clamp_u8(value: i32) -> u32 {
    return u32(clamp(value, 0, 255));
}

fn yuv_to_rgb(luma: u32, cb: u32, cr: u32) -> vec3<u32> {
    let chroma_blue = i32(cb) - 128;
    let chroma_red = i32(cr) - 128;
    if settings.yuv_encoding == 1u {
        let scaled = i32(luma) * 256;
        let red = (scaled + 359 * chroma_red + 128) >> 8u;
        let green = (scaled - 88 * chroma_blue - 183 * chroma_red + 128) >> 8u;
        let blue = (scaled + 454 * chroma_blue + 128) >> 8u;
        return vec3<u32>(clamp_u8(red), clamp_u8(green), clamp_u8(blue));
    }
    let scaled = 298 * (i32(luma) - 16) + 128;
    let bt709 = settings.yuv_encoding == 2u;
    let coefficients = select(vec4(409, -100, -208, 516), vec4(459, -55, -136, 541), bt709);
    let red = (scaled + coefficients.x * chroma_red) >> 8u;
    let green = (scaled + coefficients.y * chroma_blue + coefficients.z * chroma_red) >> 8u;
    let blue = (scaled + coefficients.w * chroma_blue) >> 8u;
    return vec3<u32>(clamp_u8(red), clamp_u8(green), clamp_u8(blue));
}

fn pack(rgb: vec3<u32>, alpha: u32) -> u32 {
    return rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (alpha << 24u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = settings.width;
    let height = settings.height;
    let index = id.x;
    if index >= width * height {
        return;
    }
    let x = index % width;
    let y = index / width;
    let row = y * settings.stride;

    var colour = 0u;
    switch settings.format {
        case 0u, 1u, 2u, 3u: {
            let at = row + x * 4u;
            let first = byte_at(at);
            let third = byte_at(at + 2u);
            var alpha = 255u;
            if settings.format == 0u || settings.format == 2u {
                alpha = byte_at(at + 3u);
            }
            var rgb = vec3<u32>(first, byte_at(at + 1u), third);
            if settings.format >= 2u {
                rgb = vec3<u32>(third, rgb.y, first);
            }
            colour = pack(rgb, alpha);
        }
        case 4u, 5u: {
            let at = row + x * 3u;
            let first = byte_at(at);
            let third = byte_at(at + 2u);
            var rgb = vec3<u32>(first, byte_at(at + 1u), third);
            if settings.format == 5u {
                rgb = vec3<u32>(third, rgb.y, first);
            }
            colour = pack(rgb, 255u);
        }
        case 6u: {
            let pair = row + (x / 2u) * 4u;
            // A pixel without a partner in an odd-width row has no chroma.
            if (width % 2u) == 1u && x == width - 1u {
                colour = pack(yuv_to_rgb(byte_at(pair), 128u, 128u), 255u);
            } else {
                let luma = byte_at(pair + (x % 2u) * 2u);
                colour = pack(yuv_to_rgb(luma, byte_at(pair + 1u), byte_at(pair + 3u)), 255u);
            }
        }
        case 7u: {
            let luma_len = settings.stride * height;
            let chroma_len = settings.chroma_stride * ((height + 1u) / 2u);
            let chroma = (y / 2u) * settings.chroma_stride + x / 2u;
            let cb = byte_at(luma_len + chroma);
            let cr = byte_at(luma_len + chroma_len + chroma);
            colour = pack(yuv_to_rgb(byte_at(row + x), cb, cr), 255u);
        }
        default: {
            let chroma = settings.stride * height + (y / 2u) * settings.chroma_stride + (x / 2u) * 2u;
            colour = pack(yuv_to_rgb(byte_at(row + x), byte_at(chroma), byte_at(chroma + 1u)), 255u);
        }
    }
    pixels[index] = colour;
}
