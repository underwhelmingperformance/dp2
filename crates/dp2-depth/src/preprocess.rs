// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::Range;

use dp2_core::{DepthError, Dimensions, FrameError, VideoFrame, sample_axis};
use ndarray::Array4;

/// Computes the horizontal focal length in pixels for a pinhole camera with
/// `width` pixels and horizontal field of view `horizontal_fov_deg` degrees.
///
/// # Errors
///
/// Returns [`DepthError::InvalidFocalLength`] if `width` is zero or
/// `horizontal_fov_deg` is not strictly within `(0.0, 180.0)`.
///
/// # Examples
///
/// ```
/// use dp2_depth::focal_length_from_fov;
///
/// let f_px = focal_length_from_fov(640, 90.0)?;
/// assert!((f_px - 320.0).abs() < 1e-4);
/// # Ok::<(), dp2_core::DepthError>(())
/// ```
pub fn focal_length_from_fov(width: u32, horizontal_fov_deg: f32) -> Result<f32, DepthError> {
    if width == 0
        || !horizontal_fov_deg.is_finite()
        || horizontal_fov_deg <= 0.0
        || horizontal_fov_deg >= 180.0
    {
        return Err(DepthError::InvalidFocalLength {
            focal_length_px: f32::NAN,
        });
    }

    let half_rad = (horizontal_fov_deg.to_radians()) * 0.5;
    #[expect(
        clippy::cast_precision_loss,
        reason = "video frame widths are well below 2^24"
    )]
    let f_px = (width as f32) / (2.0 * half_rad.tan());
    if !f_px.is_finite() || f_px <= 0.0 {
        return Err(DepthError::InvalidFocalLength {
            focal_length_px: f_px,
        });
    }

    Ok(f_px)
}

/// Scales a horizontal focal length from `input_width` to `model_width`.
#[must_use]
pub(crate) fn scale_focal_length(f_px_for_input: f32, input_width: u32, model_width: u32) -> f32 {
    if input_width == model_width || input_width == 0 {
        return f_px_for_input;
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "video frame widths are well below 2^24"
    )]
    let ratio = (model_width as f32) / (input_width as f32);
    f_px_for_input * ratio
}

/// For each output sample along one axis of a resized image, the source
/// samples that it reads and the weight of each.
///
/// Along an axis that shrinks, an output sample is the mean of the source
/// samples that it covers, and a source sample that it covers partly counts
/// for that part. Every source sample then contributes to the output, so
/// detail finer than the output's samples is averaged and does not alias.
/// Along an axis that keeps its size or grows, the two nearest source samples
/// are interpolated.
struct AxisWeights {
    taps: Vec<Taps>,
    weights: Vec<f32>,
}

/// The source samples of one output sample: `weights` is the range of their
/// weights in [`AxisWeights::weights`], and `first` is the first of them.
struct Taps {
    first: usize,
    weights: Range<usize>,
}

impl AxisWeights {
    fn new(source: usize, destination: usize) -> Self {
        let mut taps = Vec::with_capacity(destination);
        let mut weights = Vec::new();
        for index in 0..destination {
            let start = weights.len();
            let first = if source > destination {
                Self::push_covered(&mut weights, index, source, destination)
            } else {
                let (first, second, fraction) = sample_axis(index, source, destination);
                if first == second {
                    weights.push(1.0);
                } else {
                    weights.extend([1.0 - fraction, fraction]);
                }
                first
            };
            taps.push(Taps {
                first,
                weights: start..weights.len(),
            });
        }

        Self { taps, weights }
    }

    /// Appends the weights of the source samples that output sample `index`
    /// covers, and returns the first of those samples. The positions are
    /// whole numbers in units of one source sample divided by `destination`,
    /// so the shader computes the same spans.
    #[expect(
        clippy::cast_precision_loss,
        reason = "video frame sizes are well below 2^24"
    )]
    fn push_covered(
        weights: &mut Vec<f32>,
        index: usize,
        source: usize,
        destination: usize,
    ) -> usize {
        let start = index * source;
        let end = start + source;
        let first = start / destination;
        weights.extend(
            (first..)
                .take_while(|sample| sample * destination < end)
                .map(|sample| {
                    let covered =
                        end.min((sample + 1) * destination) - start.max(sample * destination);
                    covered as f32 / source as f32
                }),
        );
        first
    }

    /// The source samples of output sample `index`, each with its weight.
    fn of(&self, index: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let taps = &self.taps[index];
        (taps.first..).zip(self.weights[taps.weights.clone()].iter().copied())
    }
}

/// Converts a [`VideoFrame`] into an NCHW `f32` tensor `[1, 3, target_h,
/// target_w]` with values normalised into `[0.0, 1.0]`.
///
/// A frame of another size is resized. Where the tensor is smaller than the
/// frame, each value is the mean of the pixels that it covers. Where it is
/// larger, the two nearest pixels are interpolated.
///
/// # Errors
///
/// Returns [`FrameError::DownloadFailed`] if the frame is on a device that
/// cannot copy its pixels into host memory.
///
/// # Examples
///
/// ```
/// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
/// use dp2_depth::frame_to_nchw_f32;
///
/// let frame = VideoFrame::packed(
///     Dimensions::new(2, 1)?,
///     PixelFormat::Rgb8,
///     0,
///     1,
///     vec![255, 0, 0, 0, 255, 0],
/// )?;
/// let tensor = frame_to_nchw_f32(&frame, Dimensions::new(2, 1)?)?;
/// assert_eq!(tensor.shape(), &[1, 3, 1, 2]);
/// assert_eq!(tensor[[0, 0, 0, 0]], 1.0);
/// assert_eq!(tensor[[0, 1, 0, 1]], 1.0);
/// # Ok::<(), dp2_core::FrameError>(())
/// ```
pub fn frame_to_nchw_f32(
    frame: &VideoFrame,
    target: Dimensions,
) -> Result<Array4<f32>, FrameError> {
    let rgb = frame.to_rgb8()?;
    let src_w = frame.dimensions().width() as usize;
    let src_h = frame.dimensions().height() as usize;
    let dst_w = target.width() as usize;
    let dst_h = target.height() as usize;

    let mut tensor = Array4::<f32>::zeros((1, 3, dst_h, dst_w));

    if src_w == dst_w && src_h == dst_h {
        for y in 0..dst_h {
            for x in 0..dst_w {
                let idx = (y * dst_w + x) * 3;
                tensor[[0, 0, y, x]] = f32::from(rgb[idx]) / 255.0;
                tensor[[0, 1, y, x]] = f32::from(rgb[idx + 1]) / 255.0;
                tensor[[0, 2, y, x]] = f32::from(rgb[idx + 2]) / 255.0;
            }
        }
        return Ok(tensor);
    }

    let columns = AxisWeights::new(src_w, dst_w);
    let rows = AxisWeights::new(src_h, dst_h);
    for y in 0..dst_h {
        for x in 0..dst_w {
            let mut sum = [0.0_f32; 3];
            for (source_y, weight_y) in rows.of(y) {
                let mut row = [0.0_f32; 3];
                for (source_x, weight_x) in columns.of(x) {
                    let pixel = (source_y * src_w + source_x) * 3;
                    for (total, value) in row.iter_mut().zip(&rgb[pixel..pixel + 3]) {
                        *total += f32::from(*value) * weight_x;
                    }
                }
                for (total, value) in sum.iter_mut().zip(row) {
                    *total += value * weight_y;
                }
            }
            for (c, value) in sum.into_iter().enumerate() {
                tensor[[0, c, y, x]] = value / 255.0;
            }
        }
    }

    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use dp2_core::PixelFormat;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::a_narrower_model(1280, 640, 640.0)]
    #[case::a_wider_model(640, 1280, 2560.0)]
    #[case::the_same_width(1280, 1280, 1280.0)]
    #[case::no_input_width(0, 640, 1280.0)]
    fn a_focal_length_scales_with_the_width(
        #[case] input_width: u32,
        #[case] model_width: u32,
        #[case] expected: f32,
    ) {
        let scaled = scale_focal_length(1280.0, input_width, model_width);

        assert!(
            (scaled - expected).abs() < 1e-5,
            "{scaled} is not {expected}"
        );
    }

    #[rstest]
    #[case::zero_width(0, 60.0)]
    #[case::zero_fov(640, 0.0)]
    #[case::wide_fov(640, 180.0)]
    #[case::nan_fov(640, f32::NAN)]
    fn focal_length_rejects_invalid_fov(#[case] width: u32, #[case] fov: f32) {
        assert_matches!(
            focal_length_from_fov(width, fov),
            Err(DepthError::InvalidFocalLength { .. })
        );
    }

    #[test]
    fn frame_to_nchw_resizes_and_normalises() -> Result<(), Box<dyn std::error::Error>> {
        let frame = VideoFrame::packed(
            Dimensions::new(2, 2)?,
            PixelFormat::Bgra8,
            0,
            0,
            vec![
                0, 0, 255, 255, 0, 0, 255, 255, 0, 255, 0, 255, 0, 255, 0, 255,
            ],
        )?;

        let tensor = frame_to_nchw_f32(&frame, Dimensions::new(1, 1)?)?;
        assert_eq!(tensor.shape(), &[1, 3, 1, 1]);
        assert!((tensor[[0, 0, 0, 0]] - 0.5).abs() < 1e-5);
        assert!((tensor[[0, 1, 0, 0]] - 0.5).abs() < 1e-5);
        assert!((tensor[[0, 2, 0, 0]] - 0.0).abs() < 1e-5);
        Ok(())
    }

    #[rstest]
    #[case::a_whole_number_of_pixels((3, 3), &[90, 0, 0, 0, 0, 0, 0, 0, 0], (1, 1), &[10.0])]
    #[case::part_of_a_pixel((3, 1), &[30, 60, 90], (2, 1), &[40.0, 80.0])]
    #[case::narrower_and_taller((4, 1), &[10, 30, 50, 70], (2, 2), &[20.0, 60.0, 20.0, 60.0])]
    fn a_smaller_tensor_averages_the_pixels_that_each_value_covers(
        #[case] input: (u32, u32),
        #[case] grey: &[u8],
        #[case] target: (u32, u32),
        #[case] expected: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let frame = VideoFrame::packed(
            Dimensions::new(input.0, input.1)?,
            PixelFormat::Rgb8,
            0,
            0,
            grey.iter().flat_map(|value| [*value; 3]).collect(),
        )?;

        let tensor = frame_to_nchw_f32(&frame, Dimensions::new(target.0, target.1)?)?;

        let levels: Vec<f32> = tensor
            .iter()
            .map(|value| (value * 255.0 * 1000.0).round() / 1000.0)
            .collect();
        assert_eq!(levels, expected.repeat(3));
        Ok(())
    }
}
