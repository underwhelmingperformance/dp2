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

impl EncodedBuffer {
    pub(crate) fn layout(
        dimensions: Dimensions,
        format: PixelFormat,
        alignment: usize,
    ) -> Result<Self, PipeWireError> {
        let too_large = || PipeWireError::FrameTooLarge {
            width: dimensions.width(),
            height: dimensions.height(),
        };
        let stride = (dimensions.width() as usize)
            .checked_mul(format.bytes_per_pixel())
            .and_then(|row| row.checked_next_multiple_of(alignment))
            .ok_or_else(too_large)?;
        let size = stride
            .checked_mul(dimensions.height() as usize)
            .ok_or_else(too_large)?;
        Ok(Self { size, stride })
    }
}

/// Encodes `frame` into a PipeWire output SPA buffer slice with the negotiated
/// dimensions and pixel format.
///
/// When `frame.dimensions()` differs from `dst_dimensions`, nearest-neighbour
/// scaling fills the destination buffer.
///
/// # Errors
///
/// Returns [`PipeWireError::OutputBufferTooSmall`] if `dst` is smaller than the
/// encoded frame size, or [`PipeWireError::FrameTooLarge`] if the size
/// overflows.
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
    let layout = EncodedBuffer::layout(dst_dimensions, dst_format, 1)?;
    encode_spa_frame_with_layout(
        frame,
        dst_format,
        dst_dimensions,
        layout,
        Scaling::Stretch,
        dst,
    )
}

#[derive(Clone, Copy)]
pub(crate) enum Scaling {
    Stretch,
    #[cfg(any(target_os = "linux", test))]
    Contain,
}

pub(crate) fn encode_spa_frame_with_layout(
    frame: &VideoFrame,
    dst_format: PixelFormat,
    dst_dimensions: Dimensions,
    layout: EncodedBuffer,
    scaling: Scaling,
    dst: &mut [u8],
) -> Result<EncodedBuffer, PipeWireError> {
    let dst_w = dst_dimensions.width() as usize;
    let dst_h = dst_dimensions.height() as usize;
    let dst_bpp = dst_format.bytes_per_pixel();
    let row_bytes = dst_w * dst_bpp;

    let Some(dst) = dst.get_mut(..layout.size) else {
        return Err(PipeWireError::OutputBufferTooSmall {
            actual: dst.len(),
            required: layout.size,
        });
    };

    if frame.dimensions() == dst_dimensions && frame.format() == dst_format {
        let src = frame.data()?;
        let src_stride = frame.stride();
        for (y, row) in dst.chunks_exact_mut(layout.stride).enumerate() {
            let src_row = &src[y * src_stride..y * src_stride + row_bytes];
            let (dst_row, padding) = row.split_at_mut(row_bytes);
            dst_row.copy_from_slice(src_row);
            padding.fill(0);
        }
        return Ok(layout);
    }

    let rgb = frame.to_rgb8()?;
    let src_w = frame.dimensions().width() as usize;
    let src_h = frame.dimensions().height() as usize;
    let (fit_w, fit_h) = match scaling {
        Scaling::Stretch => (dst_w, dst_h),
        #[cfg(any(target_os = "linux", test))]
        Scaling::Contain => {
            let scale_to_fit = |limit: u32, src: u32, dst: u32, other: u32| {
                let scaled = (u64::from(src) * u64::from(dst)) / u64::from(other);
                usize::try_from(scaled.clamp(1, u64::from(limit)))
                    .expect("the scaled dimension fits in the destination")
            };
            (
                scale_to_fit(
                    dst_dimensions.width(),
                    frame.dimensions().width(),
                    dst_dimensions.height(),
                    frame.dimensions().height(),
                ),
                scale_to_fit(
                    dst_dimensions.height(),
                    frame.dimensions().height(),
                    dst_dimensions.width(),
                    frame.dimensions().width(),
                ),
            )
        }
    };
    let left = (dst_w - fit_w) / 2;
    let top = (dst_h - fit_h) / 2;

    for (y, row) in dst.chunks_exact_mut(layout.stride).enumerate() {
        let (pixels, padding) = row.split_at_mut(row_bytes);
        padding.fill(0);
        for (x, pixel) in pixels.chunks_exact_mut(dst_bpp).enumerate() {
            let [r, g, b] = if (left..left + fit_w).contains(&x) && (top..top + fit_h).contains(&y)
            {
                let src_x = ((x - left) * src_w) / fit_w;
                let src_y = ((y - top) * src_h) / fit_h;
                let src_idx = (src_y * src_w + src_x) * 3;
                [rgb[src_idx], rgb[src_idx + 1], rgb[src_idx + 2]]
            } else {
                [0, 0, 0]
            };
            match dst_format {
                PixelFormat::Rgba8 => pixel.copy_from_slice(&[r, g, b, 255]),
                PixelFormat::Bgra8 => pixel.copy_from_slice(&[b, g, r, 255]),
                PixelFormat::Rgb8 => pixel.copy_from_slice(&[r, g, b]),
                PixelFormat::Bgr8 => pixel.copy_from_slice(&[b, g, r]),
            }
        }
    }

    Ok(layout)
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::copy(PixelFormat::Rgba8, [11, 22, 33, 44, 0, 0, 0, 0, 55, 66, 77, 88, 0, 0, 0, 0])]
    #[case::convert(PixelFormat::Bgr8, [33, 22, 11, 0, 0, 0, 0, 0, 77, 66, 55, 0, 0, 0, 0, 0])]
    fn encodes_each_row_at_its_padded_stride(
        #[case] format: PixelFormat,
        #[case] expected: [u8; 16],
    ) -> Result<(), PipeWireError> {
        let dimensions = Dimensions::new(1, 2)?;
        let frame = VideoFrame::packed(
            dimensions,
            PixelFormat::Rgba8,
            0,
            0,
            vec![11, 22, 33, 44, 55, 66, 77, 88],
        )?;
        let layout = EncodedBuffer {
            stride: 8,
            size: 16,
        };
        let mut bytes = [u8::MAX; 16];
        let encoded = encode_spa_frame_with_layout(
            &frame,
            format,
            dimensions,
            layout,
            Scaling::Stretch,
            &mut bytes,
        )?;
        assert_eq!((encoded, bytes), (layout, expected));
        Ok(())
    }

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
    fn encode_preserves_the_whole_image_and_its_orientation()
    -> Result<(), Box<dyn std::error::Error>> {
        let frame = VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Rgb8,
            0,
            1,
            vec![255, 0, 0, 0, 0, 255],
        )?;
        let mut pixels = [1; 32];
        let dimensions = Dimensions::new(2, 4)?;
        let format = PixelFormat::Rgba8;
        let layout = EncodedBuffer::layout(dimensions, format, 1)?;
        let encoded = encode_spa_frame_with_layout(
            &frame,
            format,
            dimensions,
            layout,
            Scaling::Contain,
            &mut pixels,
        )?;
        assert_eq!(
            (encoded, pixels),
            (
                EncodedBuffer {
                    size: 32,
                    stride: 8
                },
                [
                    0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 0, 255, 0, 0,
                    0, 255, 0, 0, 0, 255, 0, 0, 0, 255,
                ]
            ),
        );
        Ok(())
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
        let mut out = vec![0u8; 4 * 8];
        let encoded =
            encode_spa_frame(&frame, PixelFormat::Bgra8, Dimensions::new(4, 2)?, &mut out)?;
        assert_eq!(
            encoded,
            EncodedBuffer {
                size: 32,
                stride: 16
            }
        );
        assert_eq!(
            out,
            vec![
                30, 20, 10, 255, 30, 20, 10, 255, 60, 50, 40, 255, 60, 50, 40, 255, 30, 20, 10,
                255, 30, 20, 10, 255, 60, 50, 40, 255, 60, 50, 40, 255,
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
