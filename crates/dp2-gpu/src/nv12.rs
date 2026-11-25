// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::Dimensions;

use crate::GpuError;

/// A tightly packed NV12 frame: the full-resolution luma plane followed by
/// the interleaved chroma plane at half resolution in each direction.
#[derive(Debug, Clone, Copy)]
pub struct Nv12Frame<'a> {
    dimensions: Dimensions,
    bytes: &'a [u8],
}

impl<'a> Nv12Frame<'a> {
    /// Wraps `bytes` as an NV12 frame of `dimensions`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::FrameTooSmall`] if `bytes` is shorter than the
    /// two planes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::Nv12Frame;
    ///
    /// let dimensions = Dimensions::new(2, 2)?;
    /// let frame = Nv12Frame::new(dimensions, &[16, 16, 16, 16, 128, 128])?;
    /// assert_eq!(frame.luma().len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(dimensions: Dimensions, bytes: &'a [u8]) -> Result<Self, GpuError> {
        let required = luma_len(dimensions) + chroma_len(dimensions);
        if bytes.len() < required {
            return Err(GpuError::FrameTooSmall {
                actual: bytes.len(),
                required,
            });
        }
        Ok(Self { dimensions, bytes })
    }

    /// The frame's dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::Nv12Frame;
    ///
    /// let dimensions = Dimensions::new(2, 2)?;
    /// let frame = Nv12Frame::new(dimensions, &[0; 6])?;
    /// assert_eq!(frame.dimensions(), dimensions);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The luma plane, one byte per pixel.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::Nv12Frame;
    ///
    /// let frame = Nv12Frame::new(Dimensions::new(2, 2)?, &[1, 2, 3, 4, 5, 6])?;
    /// assert_eq!(frame.luma(), &[1, 2, 3, 4]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn luma(&self) -> &'a [u8] {
        &self.bytes[..luma_len(self.dimensions)]
    }

    /// The chroma plane, a Cb and Cr byte for each 2x2 block of pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::Nv12Frame;
    ///
    /// let frame = Nv12Frame::new(Dimensions::new(2, 2)?, &[1, 2, 3, 4, 5, 6])?;
    /// assert_eq!(frame.chroma(), &[5, 6]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn chroma(&self) -> &'a [u8] {
        let start = luma_len(self.dimensions);
        &self.bytes[start..start + chroma_len(self.dimensions)]
    }
}

/// The chroma plane's dimensions in Cb/Cr pairs.
pub(crate) fn chroma_dimensions(dimensions: Dimensions) -> (u32, u32) {
    (
        dimensions.width().div_ceil(2),
        dimensions.height().div_ceil(2),
    )
}

pub(crate) fn luma_len(dimensions: Dimensions) -> usize {
    dimensions.width() as usize * dimensions.height() as usize
}

pub(crate) fn chroma_len(dimensions: Dimensions) -> usize {
    let (width, height) = chroma_dimensions(dimensions);
    width as usize * height as usize * 2
}
