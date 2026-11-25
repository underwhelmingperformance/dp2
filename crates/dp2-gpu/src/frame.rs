// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::Dimensions;

use crate::GpuError;

/// How a frame's pixels are laid out in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameLayout {
    /// The full-resolution luma plane followed by the interleaved Cb/Cr plane
    /// at half resolution in each direction.
    Nv12,
    /// Four bytes per pixel: red, green, blue, alpha.
    Rgba8,
    /// Four bytes per pixel: blue, green, red, alpha.
    Bgra8,
}

impl FrameLayout {
    /// The number of bytes in a tightly packed frame of `dimensions`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::FrameLayout;
    ///
    /// let dimensions = Dimensions::new(4, 2)?;
    /// assert_eq!(FrameLayout::Nv12.byte_len(dimensions), 12);
    /// assert_eq!(FrameLayout::Rgba8.byte_len(dimensions), 32);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn byte_len(self, dimensions: Dimensions) -> usize {
        match self {
            Self::Nv12 => luma_len(dimensions) + chroma_len(dimensions),
            Self::Rgba8 | Self::Bgra8 => dimensions.pixel_count() * 4,
        }
    }
}

/// The bytes of one tightly packed frame.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    layout: FrameLayout,
    dimensions: Dimensions,
    bytes: &'a [u8],
}

impl<'a> Frame<'a> {
    /// Wraps `bytes` as a frame of `dimensions` laid out as `layout`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::FrameTooSmall`] if `bytes` is shorter than the
    /// layout needs.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{Frame, FrameLayout};
    ///
    /// let frame = Frame::new(FrameLayout::Nv12, Dimensions::new(2, 2)?, &[16; 6])?;
    /// assert_eq!(frame.layout(), FrameLayout::Nv12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        layout: FrameLayout,
        dimensions: Dimensions,
        bytes: &'a [u8],
    ) -> Result<Self, GpuError> {
        let required = layout.byte_len(dimensions);
        if bytes.len() < required {
            return Err(GpuError::FrameTooSmall {
                actual: bytes.len(),
                required,
            });
        }
        Ok(Self {
            layout,
            dimensions,
            bytes: &bytes[..required],
        })
    }

    /// How the frame's pixels are laid out.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{Frame, FrameLayout};
    ///
    /// let frame = Frame::new(FrameLayout::Rgba8, Dimensions::new(1, 1)?, &[0; 4])?;
    /// assert_eq!(frame.layout(), FrameLayout::Rgba8);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn layout(&self) -> FrameLayout {
        self.layout
    }

    /// The frame's dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{Frame, FrameLayout};
    ///
    /// let dimensions = Dimensions::new(1, 1)?;
    /// let frame = Frame::new(FrameLayout::Bgra8, dimensions, &[0; 4])?;
    /// assert_eq!(frame.dimensions(), dimensions);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The frame's bytes, exactly as many as the layout needs.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{Frame, FrameLayout};
    ///
    /// let frame = Frame::new(FrameLayout::Rgba8, Dimensions::new(1, 1)?, &[1, 2, 3, 4, 5])?;
    /// assert_eq!(frame.bytes(), &[1, 2, 3, 4]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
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
    dimensions.pixel_count()
}

fn chroma_len(dimensions: Dimensions) -> usize {
    let (width, height) = chroma_dimensions(dimensions);
    width as usize * height as usize * 2
}
