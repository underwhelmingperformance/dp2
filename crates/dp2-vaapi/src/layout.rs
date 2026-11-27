// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::{CaptureFormat, Dimensions};

use crate::{error::VaapiError, jpeg::Frame};

/// The chroma subsampling of a JPEG image, which decides the layout of the
/// surface that the decoder writes. AMD's JPEG engine writes the image's own
/// subsampling, so a surface with another layout is too small for the chroma
/// and the engine writes past it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sampling {
    /// Chroma at half the horizontal resolution, written as packed YUY2.
    Yuv422,
    /// Chroma at half the horizontal and vertical resolution, written as
    /// NV12.
    Yuv420,
}

impl Sampling {
    /// The subsampling of `frame`, which has one luma component followed by
    /// two chroma components that are not subsampled within an MCU.
    pub(crate) fn of(frame: &Frame) -> Result<Self, VaapiError> {
        let factors: Vec<(u8, u8)> = frame
            .components
            .iter()
            .map(|component| (component.horizontal_sampling, component.vertical_sampling))
            .collect();
        match factors.as_slice() {
            [(2, 1), (1, 1), (1, 1)] => Ok(Self::Yuv422),
            [(2, 2), (1, 1), (1, 1)] => Ok(Self::Yuv420),
            _ => Err(VaapiError::UnsupportedSampling { factors }),
        }
    }

    /// The layout of a decoded frame for the importer.
    pub(crate) const fn capture_format(self) -> CaptureFormat {
        match self {
            Self::Yuv422 => CaptureFormat::Yuy2,
            Self::Yuv420 => CaptureFormat::Nv12,
        }
    }

    /// The DRM format code of the decoded frame.
    pub(crate) const fn drm_format(self) -> u32 {
        match self {
            Self::Yuv422 => u32::from_le_bytes(*b"YUYV"),
            Self::Yuv420 => u32::from_le_bytes(*b"NV12"),
        }
    }

    /// The bytes of each pixel in the first plane.
    const fn luma_bytes(self) -> u32 {
        match self {
            Self::Yuv422 => 2,
            Self::Yuv420 => 1,
        }
    }
}

/// What identifies the surface that a frame needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SurfaceKey {
    pub(crate) dimensions: Dimensions,
    pub(crate) sampling: Sampling,
}

impl SurfaceKey {
    /// The surface for `frame`, which must have the `expected` size that the
    /// camera negotiated. The check keeps a frame's header from choosing the
    /// size of the surface that the decoder allocates.
    pub(crate) fn new(frame: &Frame, expected: Dimensions) -> Result<Self, VaapiError> {
        let (width, height) = (frame.width, frame.height);
        if (u32::from(width), u32::from(height)) != (expected.width(), expected.height()) {
            return Err(VaapiError::WrongSize {
                expected,
                width,
                height,
            });
        }
        Ok(Self {
            dimensions: expected,
            sampling: Sampling::of(frame)?,
        })
    }
}

/// `DRM_FORMAT_MOD_LINEAR`.
const LINEAR: u64 = 0;

/// One memory object of an exported surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExportedObject {
    pub(crate) size: u32,
    pub(crate) modifier: u64,
}

/// One layer of an exported surface, as `VADRMPRIMESurfaceDescriptor`
/// describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExportedLayer {
    pub(crate) drm_format: u32,
    pub(crate) planes: u32,
    pub(crate) object_index: [u8; 4],
    pub(crate) offset: [u32; 4],
    pub(crate) pitch: [u32; 4],
}

/// Where a decoded frame is in the DMA-BUF of its surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SurfaceLayout {
    /// The length of a row of the first plane in bytes. NV12's chroma rows
    /// have the same stride.
    pub(crate) stride: usize,
    /// The bytes from the start of the DMA-BUF that the frame uses.
    pub(crate) len: usize,
}

/// Checks that an exported surface has the layout that the importer reads:
/// one linear object, with the planes of `sampling` one after the other for
/// a frame of `width` by `height` pixels.
pub(crate) fn check_export(
    objects: &[ExportedObject],
    layers: &[ExportedLayer],
    sampling: Sampling,
    width: u32,
    height: u32,
) -> Result<SurfaceLayout, VaapiError> {
    let ([object], [layer]) = (objects, layers) else {
        return Err(VaapiError::UnsupportedLayout {
            objects: objects.len(),
            layers: layers.len(),
            modifier: objects.first().map_or(LINEAR, |object| object.modifier),
        });
    };
    let unsupported = || VaapiError::UnsupportedLayout {
        objects: 1,
        layers: 1,
        modifier: object.modifier,
    };
    if object.modifier != LINEAR || layer.drm_format != sampling.drm_format() {
        return Err(unsupported());
    }

    let stride = layer.pitch[0];
    let row = width * sampling.luma_bytes();
    let luma_len = u64::from(stride) * u64::from(height);
    let len = match (sampling, layer.planes) {
        (Sampling::Yuv422, 1) if layer.offset[0] == 0 && stride >= row => luma_len,
        (Sampling::Yuv420, 2)
            if layer.offset[0] == 0
                && u64::from(layer.offset[1]) == luma_len
                && layer.pitch[1] == stride
                && layer.object_index[1] == 0
                && stride >= row.next_multiple_of(2) =>
        {
            luma_len + u64::from(stride) * u64::from(height.div_ceil(2))
        }
        _ => return Err(unsupported()),
    };
    if len > u64::from(object.size) {
        return Err(unsupported());
    }
    Ok(SurfaceLayout {
        stride: usize::try_from(stride).map_err(|_| unsupported())?,
        len: usize::try_from(len).map_err(|_| unsupported())?,
    })
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::jpeg::FrameComponent;

    fn frame(factors: &[(u8, u8)]) -> Frame {
        Frame {
            width: 64,
            height: 32,
            components: factors
                .iter()
                .zip(1..)
                .map(|(&(horizontal, vertical), id)| FrameComponent {
                    id,
                    horizontal_sampling: horizontal,
                    vertical_sampling: vertical,
                    quantisation_table: 0,
                })
                .collect(),
        }
    }

    #[rstest]
    #[case::yuv_422(&[(2, 1), (1, 1), (1, 1)], Sampling::Yuv422, CaptureFormat::Yuy2)]
    #[case::yuv_420(&[(2, 2), (1, 1), (1, 1)], Sampling::Yuv420, CaptureFormat::Nv12)]
    fn chooses_the_surface_from_the_subsampling(
        #[case] factors: &[(u8, u8)],
        #[case] sampling: Sampling,
        #[case] format: CaptureFormat,
    ) -> Result<(), VaapiError> {
        let chosen = Sampling::of(&frame(factors))?;
        assert_eq!((chosen, chosen.capture_format()), (sampling, format));
        Ok(())
    }

    #[rstest]
    #[case::yuv_444(&[(1, 1), (1, 1), (1, 1)])]
    #[case::yuv_440(&[(1, 2), (1, 1), (1, 1)])]
    #[case::yuv_411(&[(4, 1), (1, 1), (1, 1)])]
    #[case::grey(&[(1, 1)])]
    #[case::subsampled_chroma(&[(2, 2), (1, 1), (2, 1)])]
    #[case::cmyk(&[(1, 1), (1, 1), (1, 1), (1, 1)])]
    fn rejects_other_subsampling(#[case] factors: &[(u8, u8)]) {
        assert_matches!(
            Sampling::of(&frame(factors)),
            Err(VaapiError::UnsupportedSampling { factors: actual }) if actual == factors
        );
    }

    #[test]
    fn a_frame_of_the_expected_size_has_a_surface() -> Result<(), Box<dyn std::error::Error>> {
        let key = SurfaceKey::new(&frame(&[(2, 1), (1, 1), (1, 1)]), Dimensions::new(64, 32)?)?;

        assert_eq!(
            key,
            SurfaceKey {
                dimensions: Dimensions::new(64, 32)?,
                sampling: Sampling::Yuv422,
            }
        );
        Ok(())
    }

    #[test]
    fn rejects_frames_of_another_size() -> Result<(), Box<dyn std::error::Error>> {
        let expected = Dimensions::new(640, 480)?;

        assert_matches!(
            SurfaceKey::new(&frame(&[(2, 1), (1, 1), (1, 1)]), expected),
            Err(VaapiError::WrongSize { expected: actual_expected, width: 64, height: 32 })
                if actual_expected == expected
        );
        Ok(())
    }

    fn yuy2_layer(pitch: u32) -> ExportedLayer {
        ExportedLayer {
            drm_format: Sampling::Yuv422.drm_format(),
            planes: 1,
            object_index: [0; 4],
            offset: [0; 4],
            pitch: [pitch, 0, 0, 0],
        }
    }

    fn nv12_layer(pitch: u32, chroma_offset: u32) -> ExportedLayer {
        ExportedLayer {
            drm_format: Sampling::Yuv420.drm_format(),
            planes: 2,
            object_index: [0; 4],
            offset: [0, chroma_offset, 0, 0],
            pitch: [pitch, pitch, 0, 0],
        }
    }

    const fn linear(size: u32) -> ExportedObject {
        ExportedObject {
            size,
            modifier: LINEAR,
        }
    }

    #[rstest]
    #[case::yuy2(Sampling::Yuv422, yuy2_layer(2560), 2560 * 720)]
    #[case::nv12(Sampling::Yuv420, nv12_layer(1280, 1280 * 720), 1280 * 720 * 3 / 2)]
    fn reads_a_linear_export(
        #[case] sampling: Sampling,
        #[case] layer: ExportedLayer,
        #[case] len: usize,
    ) -> Result<(), VaapiError> {
        let stride = layer.pitch[0] as usize;
        assert_eq!(
            check_export(&[linear(4 << 20)], &[layer], sampling, 1280, 720)?,
            SurfaceLayout { stride, len }
        );
        Ok(())
    }

    #[rstest]
    #[case::tiled(
        &[ExportedObject { size: 4 << 20, modifier: 0x0200_0000_0840_1b04 }],
        &[yuy2_layer(2560)],
        Sampling::Yuv422
    )]
    #[case::two_objects(&[linear(4 << 20), linear(4 << 20)], &[yuy2_layer(2560)], Sampling::Yuv422)]
    #[case::separate_layers(
        &[linear(4 << 20)],
        &[yuy2_layer(2560), yuy2_layer(2560)],
        Sampling::Yuv422
    )]
    #[case::other_format(&[linear(4 << 20)], &[nv12_layer(1280, 1280 * 720)], Sampling::Yuv422)]
    #[case::short_rows(&[linear(4 << 20)], &[yuy2_layer(2000)], Sampling::Yuv422)]
    #[case::too_small(&[linear(2560 * 719)], &[yuy2_layer(2560)], Sampling::Yuv422)]
    #[case::aligned_chroma(
        &[linear(4 << 20)],
        &[nv12_layer(1280, 1280 * 736)],
        Sampling::Yuv420
    )]
    fn rejects_other_exports(
        #[case] objects: &[ExportedObject],
        #[case] layers: &[ExportedLayer],
        #[case] sampling: Sampling,
    ) {
        assert_matches!(
            check_export(objects, layers, sampling, 1280, 720),
            Err(VaapiError::UnsupportedLayout { .. })
        );
    }
}
