// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Decoding of Motion JPEG frames by a hardware decoder, such as one behind
//! VA-API.

use std::{
    os::fd::{AsFd, OwnedFd},
    sync::Arc,
};

use crate::{CaptureFormat, CapturedFrame, Dimensions, DmaBufPlane, ErrorCause};

/// A JPEG image that a hardware decoder decoded into a DMA-BUF. The pixels
/// are full-range YCbCr, as JPEG stores them, laid out as `format`.
#[derive(Debug)]
pub struct DecodedJpeg {
    dma_buf: DecodedBuffer,
    format: CaptureFormat,
    dimensions: Dimensions,
    stride: usize,
    len: usize,
}

#[derive(Debug)]
enum DecodedBuffer {
    Owned(OwnedFd),
    Shared(Arc<OwnedFd>),
}

impl AsFd for DecodedBuffer {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        match self {
            Self::Owned(fd) => fd.as_fd(),
            Self::Shared(fd) => fd.as_fd(),
        }
    }
}

impl DecodedJpeg {
    /// Describes the image in the first `len` bytes of `dma_buf`, laid out
    /// as `format` with rows of `stride` bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, DecodedJpeg, Dimensions};
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let decoded = DecodedJpeg::new(
    ///     file.into(),
    ///     CaptureFormat::Yuy2,
    ///     Dimensions::new(2, 2)?,
    ///     4,
    ///     8,
    /// );
    /// assert_eq!(decoded.format(), CaptureFormat::Yuy2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn new(
        dma_buf: OwnedFd,
        format: CaptureFormat,
        dimensions: Dimensions,
        stride: usize,
        len: usize,
    ) -> Self {
        Self {
            dma_buf: DecodedBuffer::Owned(dma_buf),
            format,
            dimensions,
            stride,
            len,
        }
    }

    /// Describes an image in a shared DMA-BUF. The decoder can retain an
    /// `Arc` and reuse its surface once the last decoded image drops.
    ///
    /// # Examples
    /// ```
    /// use std::{fs::File, os::fd::OwnedFd, sync::Arc};
    ///
    /// use dp2_core::{CaptureFormat, DecodedJpeg, Dimensions};
    /// let buffer = Arc::new(OwnedFd::from(File::open("/dev/null")?));
    /// let image = DecodedJpeg::from_shared_dma_buf(
    ///     Arc::clone(&buffer),
    ///     CaptureFormat::Nv12,
    ///     Dimensions::new(2, 2)?,
    ///     2,
    ///     6,
    /// );
    /// assert_eq!(Arc::strong_count(&buffer), 2);
    /// drop(image);
    /// assert_eq!(Arc::strong_count(&buffer), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn from_shared_dma_buf(
        dma_buf: Arc<OwnedFd>,
        format: CaptureFormat,
        dimensions: Dimensions,
        stride: usize,
        len: usize,
    ) -> Self {
        Self {
            dma_buf: DecodedBuffer::Shared(dma_buf),
            format,
            dimensions,
            stride,
            len,
        }
    }

    /// The layout of the decoded pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, DecodedJpeg, Dimensions};
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let decoded = DecodedJpeg::new(
    ///     file.into(),
    ///     CaptureFormat::Nv12,
    ///     Dimensions::new(2, 2)?,
    ///     2,
    ///     6,
    /// );
    /// assert_eq!(decoded.format(), CaptureFormat::Nv12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn format(&self) -> CaptureFormat {
        self.format
    }

    /// Describes the decoded image as a captured frame with `timestamp_ns`
    /// and `sequence`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedPixels, DecodedJpeg, Dimensions};
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let decoded =
    ///     DecodedJpeg::new(file.into(), CaptureFormat::Yuy2, Dimensions::new(2, 2)?, 4, 8);
    /// let frame = decoded.frame(10, 3);
    /// assert!(matches!(frame.source(), CapturedPixels::DmaBuf(plane) if plane.len() == 8));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn frame(&self, timestamp_ns: u64, sequence: u64) -> CapturedFrame<'_> {
        CapturedFrame::from_dma_buf(
            self.dimensions,
            self.format,
            DmaBufPlane::new(self.dma_buf.as_fd(), 0, self.len),
            self.stride,
            timestamp_ns,
            sequence,
        )
    }
}

/// Why a hardware decoder did not decode an image.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HardwareDecodeError {
    /// The decoder cannot decode this kind of image, such as one with
    /// chroma subsampling that the hardware does not write. Other images can
    /// still succeed.
    #[error("the hardware decoder cannot decode this image")]
    Unsupported(#[source] ErrorCause),
    /// The decoder failed, and later images are likely to fail too.
    #[error("the hardware decoder failed")]
    Failed(#[source] ErrorCause),
}

/// Waits for a requested hardware JPEG decode outside the capture thread.
pub type PendingJpeg = Box<dyn FnOnce() -> Result<DecodedJpeg, HardwareDecodeError> + Send>;

/// Decodes JPEG images in hardware.
pub trait HardwareJpegDecoder: Send + Sync {
    /// Decodes the JPEG image in `jpeg`, which must have the size
    /// `dimensions` that the camera negotiated. The decoder may reuse the
    /// buffer when the returned image drops.
    ///
    /// # Errors
    ///
    /// Returns [`HardwareDecodeError::Unsupported`] for images of another
    /// size and images that the decoder cannot decode, and
    /// [`HardwareDecodeError::Failed`] when the decoder fails.
    fn decode(
        &self,
        jpeg: &[u8],
        dimensions: Dimensions,
    ) -> Result<DecodedJpeg, HardwareDecodeError>;

    /// Requests a JPEG decode without waiting for it. The returned job can
    /// decode the image or wait for a hardware decoder to finish.
    ///
    /// # Examples
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{Dimensions, HardwareJpegDecoder, PendingJpeg};
    /// fn request(
    ///     decoder: Arc<dyn HardwareJpegDecoder>,
    ///     jpeg: Arc<[u8]>,
    ///     size: Dimensions,
    /// ) -> PendingJpeg {
    ///     decoder.submit(jpeg, size)
    /// }
    /// ```
    fn submit(self: Arc<Self>, jpeg: Arc<[u8]>, dimensions: Dimensions) -> PendingJpeg
    where
        Self: 'static,
    {
        Box::new(move || self.decode(&jpeg, dimensions))
    }
}
