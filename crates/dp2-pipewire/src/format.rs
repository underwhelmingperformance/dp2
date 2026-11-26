// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::{CaptureFormat, Dimensions, PixelFormat, VideoFrame};

use crate::PipeWireError;

/// Subset of SPA raw video formats supported by `dp2-pipewire`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaVideoFormat {
    /// 32-bit RGBA (`SPA_VIDEO_FORMAT_RGBA`).
    Rgba,
    /// 32-bit `RGBx` (`SPA_VIDEO_FORMAT_RGBx`).
    Rgbx,
    /// 32-bit BGRA (`SPA_VIDEO_FORMAT_BGRA`).
    Bgra,
    /// 32-bit `BGRx` (`SPA_VIDEO_FORMAT_BGRx`).
    Bgrx,
    /// 24-bit RGB (`SPA_VIDEO_FORMAT_RGB`).
    Rgb,
    /// 24-bit BGR (`SPA_VIDEO_FORMAT_BGR`).
    Bgr,
    /// Packed 4:2:2 YUV (`SPA_VIDEO_FORMAT_YUY2`).
    Yuy2,
    /// Planar 4:2:0 YUV (`SPA_VIDEO_FORMAT_I420`).
    I420,
    /// Semi-planar 4:2:0 YUV (`SPA_VIDEO_FORMAT_NV12`).
    Nv12,
}

impl From<PixelFormat> for SpaVideoFormat {
    fn from(format: PixelFormat) -> Self {
        match format {
            PixelFormat::Rgba8 => Self::Rgba,
            PixelFormat::Bgra8 => Self::Bgra,
            PixelFormat::Rgb8 => Self::Rgb,
            PixelFormat::Bgr8 => Self::Bgr,
        }
    }
}

impl From<SpaVideoFormat> for CaptureFormat {
    fn from(format: SpaVideoFormat) -> Self {
        match format {
            SpaVideoFormat::Rgba => Self::Rgba,
            SpaVideoFormat::Rgbx => Self::Rgbx,
            SpaVideoFormat::Bgra => Self::Bgra,
            SpaVideoFormat::Bgrx => Self::Bgrx,
            SpaVideoFormat::Rgb => Self::Rgb,
            SpaVideoFormat::Bgr => Self::Bgr,
            SpaVideoFormat::Yuy2 => Self::Yuy2,
            SpaVideoFormat::I420 => Self::I420,
            SpaVideoFormat::Nv12 => Self::Nv12,
        }
    }
}

/// Converts the interleaved RGB formats. `RGBx` and `BGRx` become the formats
/// with alpha, because the padding byte has the same layout. The YUV formats
/// have no [`PixelFormat`].
impl TryFrom<SpaVideoFormat> for PixelFormat {
    type Error = PipeWireError;

    fn try_from(format: SpaVideoFormat) -> Result<Self, Self::Error> {
        match format {
            SpaVideoFormat::Rgba | SpaVideoFormat::Rgbx => Ok(Self::Rgba8),
            SpaVideoFormat::Bgra | SpaVideoFormat::Bgrx => Ok(Self::Bgra8),
            SpaVideoFormat::Rgb => Ok(Self::Rgb8),
            SpaVideoFormat::Bgr => Ok(Self::Bgr8),
            SpaVideoFormat::Yuy2 | SpaVideoFormat::I420 | SpaVideoFormat::Nv12 => {
                Err(PipeWireError::UnsupportedFormat(format!("{format:?}")))
            }
        }
    }
}

/// Metadata describing bytes written into an output PipeWire SPA buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodedBuffer {
    /// Total valid bytes written into the destination slice.
    pub size: usize,
    /// Row stride in bytes written into the destination slice.
    pub stride: usize,
}

/// Encodes `frame` into a PipeWire output SPA buffer slice with the negotiated
/// dimensions and pixel format.
///
/// When `frame.dimensions()` differs from `dst_dimensions`, nearest-neighbour
/// scaling is applied so the virtual camera output remains valid even across
/// input resolution changes.
///
/// # Errors
///
/// Returns [`PipeWireError::OutputBufferTooSmall`] if `dst` is smaller than the
/// encoded frame size.
///
/// # Examples
///
/// ```
/// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
/// use dp2_pipewire::{EncodedBuffer, encode_spa_frame};
///
/// let dims = Dimensions::new(2, 1)?;
/// let frame = VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 1, vec![10, 20, 30, 40, 50, 60])?;
/// let mut out = vec![0u8; 8];
/// let encoded = encode_spa_frame(&frame, PixelFormat::Rgba8, dims, &mut out)?;
/// assert_eq!(encoded, EncodedBuffer { size: 8, stride: 8 });
/// assert_eq!(out, vec![10, 20, 30, 255, 40, 50, 60, 255]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn encode_spa_frame(
    frame: &VideoFrame,
    dst_format: PixelFormat,
    dst_dimensions: Dimensions,
    dst: &mut [u8],
) -> Result<EncodedBuffer, PipeWireError> {
    let dst_w = dst_dimensions.width() as usize;
    let dst_h = dst_dimensions.height() as usize;
    let dst_bpp = dst_format.bytes_per_pixel();
    let dst_stride = dst_w * dst_bpp;
    let dst_size = dst_stride * dst_h;

    if dst.len() < dst_size {
        return Err(PipeWireError::OutputBufferTooSmall {
            actual: dst.len(),
            required: dst_size,
        });
    }

    if frame.dimensions() == dst_dimensions && frame.format() == dst_format {
        let src = frame.data()?;
        let src_stride = frame.stride();
        for y in 0..dst_h {
            let src_row = &src[y * src_stride..y * src_stride + dst_stride];
            let dst_row = &mut dst[y * dst_stride..(y + 1) * dst_stride];
            dst_row.copy_from_slice(src_row);
        }
        return Ok(EncodedBuffer {
            size: dst_size,
            stride: dst_stride,
        });
    }

    let rgb = frame.to_rgb8()?;
    let src_w = frame.dimensions().width() as usize;
    let src_h = frame.dimensions().height() as usize;

    for y in 0..dst_h {
        let src_y = (y * src_h) / dst_h;
        for x in 0..dst_w {
            let src_x = (x * src_w) / dst_w;
            let src_idx = (src_y * src_w + src_x) * 3;
            let r = rgb[src_idx];
            let g = rgb[src_idx + 1];
            let b = rgb[src_idx + 2];
            let dst_idx = y * dst_stride + x * dst_bpp;
            match dst_format {
                PixelFormat::Rgba8 => {
                    dst[dst_idx..dst_idx + 4].copy_from_slice(&[r, g, b, 255]);
                }
                PixelFormat::Bgra8 => {
                    dst[dst_idx..dst_idx + 4].copy_from_slice(&[b, g, r, 255]);
                }
                PixelFormat::Rgb8 => {
                    dst[dst_idx..dst_idx + 3].copy_from_slice(&[r, g, b]);
                }
                PixelFormat::Bgr8 => {
                    dst[dst_idx..dst_idx + 3].copy_from_slice(&[b, g, r]);
                }
            }
        }
    }

    Ok(EncodedBuffer {
        size: dst_size,
        stride: dst_stride,
    })
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::rgba(SpaVideoFormat::Rgba, Some(PixelFormat::Rgba8))]
    #[case::rgbx(SpaVideoFormat::Rgbx, Some(PixelFormat::Rgba8))]
    #[case::bgra(SpaVideoFormat::Bgra, Some(PixelFormat::Bgra8))]
    #[case::bgrx(SpaVideoFormat::Bgrx, Some(PixelFormat::Bgra8))]
    #[case::rgb(SpaVideoFormat::Rgb, Some(PixelFormat::Rgb8))]
    #[case::bgr(SpaVideoFormat::Bgr, Some(PixelFormat::Bgr8))]
    #[case::yuy2(SpaVideoFormat::Yuy2, None)]
    #[case::i420(SpaVideoFormat::I420, None)]
    #[case::nv12(SpaVideoFormat::Nv12, None)]
    fn converts_spa_formats_to_pixel_formats(
        #[case] format: SpaVideoFormat,
        #[case] expected: Option<PixelFormat>,
    ) {
        assert_eq!(PixelFormat::try_from(format).ok(), expected);
    }

    #[rstest]
    #[case::rgba(PixelFormat::Rgba8)]
    #[case::bgra(PixelFormat::Bgra8)]
    #[case::rgb(PixelFormat::Rgb8)]
    #[case::bgr(PixelFormat::Bgr8)]
    fn pixel_formats_survive_a_round_trip(#[case] format: PixelFormat) {
        assert_eq!(
            PixelFormat::try_from(SpaVideoFormat::from(format)).ok(),
            Some(format)
        );
    }

    #[test]
    fn encode_spa_frame_resizes_and_converts_format() -> Result<(), Box<dyn std::error::Error>> {
        let frame = VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Rgb8,
            0,
            0,
            vec![10, 20, 30, 40, 50, 60],
        )?;
        let mut out = vec![0u8; 4 * 4];
        let encoded =
            encode_spa_frame(&frame, PixelFormat::Bgra8, Dimensions::new(2, 2)?, &mut out)?;
        assert_eq!(
            encoded,
            EncodedBuffer {
                size: 16,
                stride: 8
            }
        );
        assert_eq!(
            out,
            vec![
                30, 20, 10, 255, 60, 50, 40, 255, 30, 20, 10, 255, 60, 50, 40, 255,
            ]
        );
        Ok(())
    }

    #[test]
    fn encode_rejects_short_destination_buffer() -> Result<(), Box<dyn std::error::Error>> {
        let frame = VideoFrame::packed(
            Dimensions::new(2, 2)?,
            PixelFormat::Rgba8,
            0,
            0,
            vec![0; 16],
        )?;
        let mut tiny = vec![0u8; 4];
        assert_matches!(
            encode_spa_frame(
                &frame,
                PixelFormat::Rgba8,
                Dimensions::new(2, 2)?,
                &mut tiny
            ),
            Err(PipeWireError::OutputBufferTooSmall {
                actual: 4,
                required: 16
            })
        );
        Ok(())
    }
}
