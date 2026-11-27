// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, os::fd::BorrowedFd, sync::Arc};

use derive_more::Display;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zune_jpeg::{
    JpegDecoder,
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
};

use crate::{Dimensions, ErrorCause, FrameError, PixelFormat, VideoFrame};

/// The pixel layouts that a capture stream delivers.
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CaptureFormat {
    /// 4 bytes per pixel: red, green, blue, alpha.
    #[display("RGBA")]
    Rgba,
    /// 4 bytes per pixel: red, green, blue and an unused byte.
    #[display("RGBx")]
    Rgbx,
    /// 4 bytes per pixel: blue, green, red, alpha.
    #[display("BGRA")]
    Bgra,
    /// 4 bytes per pixel: blue, green, red and an unused byte.
    #[display("BGRx")]
    Bgrx,
    /// 3 bytes per pixel: red, green, blue.
    #[display("RGB")]
    Rgb,
    /// 3 bytes per pixel: blue, green, red.
    #[display("BGR")]
    Bgr,
    /// Packed YUV 4:2:2: luma, blue chroma, luma, red chroma for each pair
    /// of pixels.
    #[display("YUY2")]
    Yuy2,
    /// Planar YUV 4:2:0: a luma plane, then quarter-size blue and red
    /// chroma planes.
    #[display("I420")]
    I420,
    /// Semi-planar YUV 4:2:0: a luma plane, then a quarter-size plane of
    /// interleaved blue and red chroma.
    #[display("NV12")]
    Nv12,
    /// Motion JPEG: each buffer contains one JPEG image.
    #[display("MJPG")]
    Mjpeg,
}

/// The matrix for converting a raw camera's YUV samples to RGB.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum YuvMatrix {
    /// ITU-R BT.601, the default when the camera omits its matrix.
    #[default]
    Bt601,
    /// ITU-R BT.709.
    Bt709,
}

/// The sample range for a raw camera's YUV data.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum YuvRange {
    /// Luma from 16 to 235 and chroma from 16 to 240. The default for raw YUV.
    #[default]
    Limited,
    /// Luma and chroma from 0 to 255.
    Full,
}

/// A linear DMA-BUF that contains a captured frame.
#[derive(Debug, Clone, Copy)]
pub struct DmaBufPlane<'a> {
    fd: BorrowedFd<'a>,
    offset: usize,
    len: usize,
}

impl<'a> DmaBufPlane<'a> {
    /// The frame that starts `offset` bytes into the DMA-BUF `fd`, which has
    /// `len` bytes from that offset onwards.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_core::DmaBufPlane;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let plane = DmaBufPlane::new(file.as_fd(), 0, 16);
    /// assert_eq!(plane.len(), 16);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn new(fd: BorrowedFd<'a>, offset: usize, len: usize) -> Self {
        Self { fd, offset, len }
    }

    /// The DMA-BUF's file descriptor.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::{AsFd, AsRawFd};
    ///
    /// use dp2_core::DmaBufPlane;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let plane = DmaBufPlane::new(file.as_fd(), 0, 16);
    /// assert_eq!(plane.fd().as_raw_fd(), file.as_raw_fd());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn fd(&self) -> BorrowedFd<'a> {
        self.fd
    }

    /// Where the frame starts in the DMA-BUF, in bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_core::DmaBufPlane;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// assert_eq!(DmaBufPlane::new(file.as_fd(), 64, 16).offset(), 64);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The number of bytes in the DMA-BUF from the offset onwards.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_core::DmaBufPlane;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// assert_eq!(DmaBufPlane::new(file.as_fd(), 0, 16).len(), 16);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the DMA-BUF has no bytes from the offset onwards.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_core::DmaBufPlane;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// assert!(DmaBufPlane::new(file.as_fd(), 0, 0).is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Where a captured frame's bytes are.
#[derive(Debug, Clone, Copy)]
pub enum CapturedPixels<'a> {
    /// Mapped into host memory.
    Mapped(&'a [u8]),
    /// In a DMA-BUF, which only an importer that
    /// [accepts DMA-BUFs](FrameImporter::accepts_dma_buf) receives.
    DmaBuf(DmaBufPlane<'a>),
}

impl CapturedPixels<'_> {
    const fn len(&self) -> usize {
        match self {
            Self::Mapped(data) => data.len(),
            Self::DmaBuf(plane) => plane.len(),
        }
    }
}

/// A camera buffer while the capture stream still owns it.
#[derive(Debug, Clone, Copy)]
pub struct CapturedFrame<'a> {
    dimensions: Dimensions,
    format: CaptureFormat,
    yuv_matrix: YuvMatrix,
    yuv_range: YuvRange,
    source: CapturedPixels<'a>,
    stride: usize,
    timestamp_ns: u64,
    sequence: u64,
}

impl<'a> CapturedFrame<'a> {
    /// Describes a mapped buffer of `format` pixels. `stride` is the length
    /// of a row of the first plane in bytes, or zero for tightly packed rows.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Rgb,
    ///     &[1, 2, 3],
    ///     0,
    ///     0,
    ///     1,
    /// );
    /// assert_eq!(frame.format(), CaptureFormat::Rgb);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn new(
        dimensions: Dimensions,
        format: CaptureFormat,
        data: &'a [u8],
        stride: usize,
        timestamp_ns: u64,
        sequence: u64,
    ) -> Self {
        Self {
            dimensions,
            format,
            yuv_matrix: YuvMatrix::Bt601,
            yuv_range: YuvRange::Limited,
            source: CapturedPixels::Mapped(data),
            stride,
            timestamp_ns,
            sequence,
        }
    }

    /// Describes a DMA-BUF of `format` pixels, with `stride` as in
    /// [`CapturedFrame::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_core::{CaptureFormat, CapturedFrame, CapturedPixels, Dimensions, DmaBufPlane};
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let plane = DmaBufPlane::new(file.as_fd(), 0, 3);
    /// let frame =
    ///     CapturedFrame::from_dma_buf(Dimensions::new(1, 1)?, CaptureFormat::Rgb, plane, 0, 0, 1);
    /// assert!(matches!(frame.source(), CapturedPixels::DmaBuf(_)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn from_dma_buf(
        dimensions: Dimensions,
        format: CaptureFormat,
        plane: DmaBufPlane<'a>,
        stride: usize,
        timestamp_ns: u64,
        sequence: u64,
    ) -> Self {
        Self {
            dimensions,
            format,
            yuv_matrix: YuvMatrix::Bt601,
            yuv_range: YuvRange::Limited,
            source: CapturedPixels::DmaBuf(plane),
            stride,
            timestamp_ns,
            sequence,
        }
    }

    /// Sets the matrix for a raw YUV frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, YuvMatrix};
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(2, 1)?,
    ///     CaptureFormat::Yuy2,
    ///     &[0; 4],
    ///     4,
    ///     0,
    ///     1,
    /// )
    /// .with_yuv_matrix(YuvMatrix::Bt709);
    /// assert_eq!(frame.yuv_matrix(), YuvMatrix::Bt709);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn with_yuv_matrix(mut self, matrix: YuvMatrix) -> Self {
        self.yuv_matrix = matrix;
        self
    }

    /// Returns the matrix for a raw YUV frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, YuvMatrix};
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(2, 1)?,
    ///     CaptureFormat::Yuy2,
    ///     &[0; 4],
    ///     4,
    ///     0,
    ///     1,
    /// );
    /// assert_eq!(frame.yuv_matrix(), YuvMatrix::Bt601);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn yuv_matrix(&self) -> YuvMatrix {
        self.yuv_matrix
    }

    /// Sets the sample range for a raw YUV frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, YuvRange};
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(2, 1)?,
    ///     CaptureFormat::Yuy2,
    ///     &[0; 4],
    ///     4,
    ///     0,
    ///     1,
    /// )
    /// .with_yuv_range(YuvRange::Full);
    /// assert_eq!(frame.yuv_range(), YuvRange::Full);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn with_yuv_range(mut self, range: YuvRange) -> Self {
        self.yuv_range = range;
        self
    }

    /// Returns the sample range for a raw YUV frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, YuvRange};
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(2, 1)?,
    ///     CaptureFormat::Yuy2,
    ///     &[0; 4],
    ///     4,
    ///     0,
    ///     1,
    /// );
    /// assert_eq!(frame.yuv_range(), YuvRange::Limited);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn yuv_range(&self) -> YuvRange {
        self.yuv_range
    }

    /// The frame's size.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = CapturedFrame::new(dims, CaptureFormat::Rgb, &[1, 2, 3], 0, 0, 1);
    /// assert_eq!(frame.dimensions(), dims);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The layout of the pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Bgr,
    ///     &[1, 2, 3],
    ///     0,
    ///     0,
    ///     1,
    /// );
    /// assert_eq!(frame.format(), CaptureFormat::Bgr);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn format(&self) -> CaptureFormat {
        self.format
    }

    /// Where the frame's bytes are.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, CapturedPixels, Dimensions};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Rgb,
    ///     &[1, 2, 3],
    ///     0,
    ///     0,
    ///     1,
    /// );
    /// assert!(matches!(frame.source(), CapturedPixels::Mapped(&[1, 2, 3])));
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn source(&self) -> CapturedPixels<'a> {
        self.source
    }

    /// The length of a row of the first plane in bytes, or zero for tightly
    /// packed rows.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Rgb,
    ///     &[1, 2, 3, 0],
    ///     4,
    ///     0,
    ///     1,
    /// );
    /// assert_eq!(frame.stride(), 4);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// The capture timestamp in nanoseconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Rgb,
    ///     &[1, 2, 3],
    ///     0,
    ///     42,
    ///     1,
    /// );
    /// assert_eq!(frame.timestamp_ns(), 42);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn timestamp_ns(&self) -> u64 {
        self.timestamp_ns
    }

    /// The frame's sequence number.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Rgb,
    ///     &[1, 2, 3],
    ///     0,
    ///     0,
    ///     7,
    /// );
    /// assert_eq!(frame.sequence(), 7);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// The length of a row of the first plane in bytes: the stride, or the
    /// packed row length when the stride is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let raw = [0; 12];
    /// let frame = CapturedFrame::new(Dimensions::new(2, 2)?, CaptureFormat::Nv12, &raw, 4, 0, 1);
    /// assert_eq!(frame.row_stride(), 4);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn row_stride(&self) -> usize {
        if self.stride == 0 {
            self.packed_row()
        } else {
            self.stride
        }
    }

    /// The length of a row of the chroma planes of NV12 and I420 in bytes,
    /// or zero for the other layouts. As in V4L2, NV12's chroma plane has
    /// the stride of the luma plane, and I420's chroma planes have half of
    /// it. Tightly packed chroma rows have one sample for every two pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let raw = [0; 24];
    /// let frame = CapturedFrame::new(Dimensions::new(2, 2)?, CaptureFormat::I420, &raw, 8, 0, 1);
    /// assert_eq!(frame.chroma_stride(), 4);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn chroma_stride(&self) -> usize {
        let samples = (self.dimensions.width() as usize).div_ceil(2);
        match self.format {
            CaptureFormat::Nv12 if self.stride == 0 => samples * 2,
            CaptureFormat::Nv12 => self.stride,
            CaptureFormat::I420 if self.stride == 0 => samples,
            CaptureFormat::I420 => self.stride / 2,
            _ => 0,
        }
    }

    /// The shortest stride that fits a row of pixels. An explicit stride
    /// for NV12 or I420 must also fit a row of chroma samples, so it is at
    /// least the width rounded up to an even number.
    const fn min_stride(&self) -> usize {
        match self.format {
            CaptureFormat::I420 | CaptureFormat::Nv12 if self.stride != 0 => {
                (self.dimensions.width() as usize).next_multiple_of(2)
            }
            _ => self.packed_row(),
        }
    }

    /// The length of one row of pixels of the first plane in bytes.
    const fn packed_row(&self) -> usize {
        let bytes_per_pixel = match self.format {
            CaptureFormat::Rgba
            | CaptureFormat::Rgbx
            | CaptureFormat::Bgra
            | CaptureFormat::Bgrx => 4,
            CaptureFormat::Rgb | CaptureFormat::Bgr => 3,
            CaptureFormat::Yuy2 => 2,
            CaptureFormat::I420 | CaptureFormat::Nv12 => 1,
            CaptureFormat::Mjpeg => 0,
        };
        (self.dimensions.width() as usize).saturating_mul(bytes_per_pixel)
    }

    /// The number of bytes that the frame's format and size use, from the
    /// start of the buffer, after checking that the buffer has them. A JPEG
    /// uses the whole buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ImportError::StrideTooSmall`] if the rows are shorter than
    /// a row of pixels, and [`ImportError::BufferTooSmall`] if the buffer is
    /// shorter than the rows of the frame or is an empty JPEG.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let raw = [1, 2, 3, 0, 0];
    /// let frame = CapturedFrame::new(Dimensions::new(1, 1)?, CaptureFormat::Rgb, &raw, 0, 0, 1);
    /// assert_eq!(frame.used_len()?, 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn used_len(&self) -> Result<usize, ImportError> {
        if self.format == CaptureFormat::Mjpeg {
            if self.source.len() == 0 {
                return Err(ImportError::BufferTooSmall {
                    format: self.format,
                    actual: 0,
                    required: 1,
                });
            }
            return Ok(self.source.len());
        }
        let height = self.dimensions.height() as usize;
        let row = self.row_stride();
        if row < self.min_stride() {
            return Err(ImportError::StrideTooSmall {
                format: self.format,
                stride: row,
                min_stride: self.min_stride(),
            });
        }
        let luma = row.saturating_mul(height);
        let chroma_rows = height.div_ceil(2);
        let required = match self.format {
            CaptureFormat::Nv12 => {
                luma.saturating_add(self.chroma_stride().saturating_mul(chroma_rows))
            }
            CaptureFormat::I420 => luma.saturating_add(
                self.chroma_stride()
                    .saturating_mul(chroma_rows)
                    .saturating_mul(2),
            ),
            _ => luma,
        };
        if self.source.len() < required {
            return Err(ImportError::BufferTooSmall {
                format: self.format,
                actual: self.source.len(),
                required,
            });
        }
        Ok(required)
    }

    /// The mapped bytes that the frame's format and size use, from the start
    /// of the buffer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`CapturedFrame::used_len`], and
    /// [`ImportError::NotMapped`] for a DMA-BUF.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions};
    ///
    /// let raw = [1, 2, 3, 0, 0];
    /// let frame = CapturedFrame::new(Dimensions::new(1, 1)?, CaptureFormat::Rgb, &raw, 0, 0, 1);
    /// assert_eq!(frame.pixels()?, &[1, 2, 3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn pixels(&self) -> Result<&'a [u8], ImportError> {
        let len = self.used_len()?;
        match self.source {
            CapturedPixels::Mapped(data) => Ok(&data[..len]),
            CapturedPixels::DmaBuf(_) => Err(ImportError::NotMapped),
        }
    }
}

/// Errors returned when a captured buffer cannot be imported.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImportError {
    /// The buffer is shorter than its format and size need.
    #[error("the {format} buffer has {actual} bytes, and the frame needs {required}")]
    BufferTooSmall {
        /// The buffer's format.
        format: CaptureFormat,
        /// The buffer's length in bytes.
        actual: usize,
        /// The length that the format and size need.
        required: usize,
    },

    /// The buffer's rows are shorter than one row of pixels.
    #[error(
        "the {format} buffer has rows of {stride} bytes, and a row of pixels needs {min_stride}"
    )]
    StrideTooSmall {
        /// The buffer's format.
        format: CaptureFormat,
        /// The length of the buffer's rows in bytes.
        stride: usize,
        /// The length of one row of pixels in bytes.
        min_stride: usize,
    },

    /// The buffer is a DMA-BUF, and the importer reads only mapped
    /// buffers.
    #[error("the importer cannot read a DMA-BUF")]
    NotMapped,

    /// Submitted device work failed before the frame was ready.
    #[error("the device could not finish importing the frame")]
    Device(#[source] ErrorCause),

    /// A DMA-BUF could not be read.
    #[error("could not read the DMA-BUF")]
    DmaBuf(#[source] ErrorCause),

    /// A JPEG frame could not be decoded.
    #[error("could not decode the JPEG frame")]
    Jpeg(#[source] ErrorCause),

    /// A JPEG frame's size differs from the negotiated size.
    #[error(
        "the JPEG frame is {}x{} pixels, and the stream negotiated {}x{}",
        actual.0,
        actual.1,
        expected.width(),
        expected.height()
    )]
    JpegSize {
        /// The negotiated size.
        expected: Dimensions,
        /// The JPEG's width and height in pixels.
        actual: (usize, usize),
    },

    /// The imported pixels do not form a valid frame.
    #[error("the imported pixels do not form a valid frame")]
    Frame(#[from] FrameError),
}

/// An import and the work that must finish before the frame can be delivered.
pub enum FrameImport {
    /// A frame that the importer has finished.
    Ready(VideoFrame),
    /// An import that can finish on the receiving thread after the capture
    /// buffer is returned.
    Deferred(Box<dyn FnOnce() -> Result<VideoFrame, ImportError> + Send>),
    /// A submitted import. Wait for completion off the capture thread and
    /// keep the capture buffer dequeued until the wait returns. The submitted
    /// work owns its device resources even if the stream removes the buffer.
    /// A failed hardware decode may return a deferred software import.
    Pending(Box<dyn FnOnce() -> Result<Self, ImportError> + Send>),
}

impl fmt::Debug for FrameImport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ready(frame) => f.debug_tuple("Ready").field(frame).finish(),
            Self::Deferred(_) => f.write_str("Deferred"),
            Self::Pending(_) => f.write_str("Pending"),
        }
    }
}

impl FrameImport {
    /// Waits for submitted work and returns the import for the receiving
    /// thread. A deferred import returns without running.
    ///
    /// # Errors
    /// Returns an error if the submitted work fails.
    ///
    /// # Examples
    /// ```
    /// use dp2_core::{Dimensions, FrameImport, PixelFormat, VideoFrame};
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgba8, 0, 1, vec![0; 4])?;
    /// let import = FrameImport::Pending(Box::new(move || Ok(FrameImport::Ready(frame))));
    /// assert!(matches!(import.wait_for_device()?, FrameImport::Ready(_)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn wait_for_device(mut self) -> Result<Self, ImportError> {
        while let Self::Pending(wait) = self {
            self = wait()?;
        }
        Ok(self)
    }

    /// Returns the frame, completing any deferred or submitted import on
    /// this thread.
    ///
    /// # Errors
    ///
    /// Returns an error if the deferred import fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, FrameImport, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgba8, 0, 1, vec![0; 4])?;
    /// let import = FrameImport::Deferred(Box::new(move || Ok(frame)));
    /// assert_eq!(import.finish()?.data()?, &[0; 4]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn finish(self) -> Result<VideoFrame, ImportError> {
        match self {
            Self::Ready(frame) => Ok(frame),
            Self::Deferred(import) => import(),
            Self::Pending(wait) => wait()?.finish(),
        }
    }
}

/// Turns captured buffers into frames that `dp2` owns.
pub trait FrameImporter: Send + Sync {
    /// Imports `frame`.
    ///
    /// # Errors
    ///
    /// Returns [`ImportError`] if the buffer is too short for its format and
    /// size, or is a DMA-BUF that the importer cannot read.
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError>;

    /// Imports `frame`, prepares it for the receiving thread, or submits
    /// device work without waiting. Only a pending import requires the
    /// capture stream to keep the buffer dequeued.
    ///
    /// # Errors
    ///
    /// Returns an error if the importer cannot read the buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{CaptureFormat, CapturedFrame, CpuImporter, Dimensions, FrameImporter};
    ///
    /// let frame = CapturedFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     CaptureFormat::Rgba,
    ///     &[0; 4],
    ///     0,
    ///     0,
    ///     1,
    /// );
    /// let prepared = Arc::new(CpuImporter).prepare_import(&frame)?;
    /// assert_eq!(prepared.finish()?.data()?, &[0; 4]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn prepare_import(
        self: Arc<Self>,
        frame: &CapturedFrame<'_>,
    ) -> Result<FrameImport, ImportError> {
        self.import(frame).map(FrameImport::Ready)
    }

    /// Whether the importer reads DMA-BUFs. A capture stream asks the camera
    /// for DMA-BUFs only when this is true.
    fn accepts_dma_buf(&self) -> bool {
        false
    }
}

/// Imports captured buffers into host memory. The RGB layouts keep their
/// stride, `RGBx` and `BGRx` become `Rgba8` and `Bgra8`, the YUV layouts
/// become packed `Rgba8` using the frame's matrix and range, and JPEG
/// frames are decoded into packed `Rgba8`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuImporter;

impl FrameImporter for CpuImporter {
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
        match frame.format() {
            CaptureFormat::Rgba | CaptureFormat::Rgbx => copy_packed(frame, PixelFormat::Rgba8),
            CaptureFormat::Bgra | CaptureFormat::Bgrx => copy_packed(frame, PixelFormat::Bgra8),
            CaptureFormat::Rgb => copy_packed(frame, PixelFormat::Rgb8),
            CaptureFormat::Bgr => copy_packed(frame, PixelFormat::Bgr8),
            CaptureFormat::Yuy2 => decode_yuy2(frame),
            CaptureFormat::I420 => decode_i420(frame),
            CaptureFormat::Nv12 => decode_nv12(frame),
            CaptureFormat::Mjpeg => decode_mjpeg(frame),
        }
    }
}

fn copy_packed(frame: &CapturedFrame<'_>, format: PixelFormat) -> Result<VideoFrame, ImportError> {
    let stride = frame.row_stride();
    let bytes = frame.pixels()?;
    Ok(VideoFrame::new(
        frame.dimensions(),
        format,
        stride,
        frame.timestamp_ns(),
        frame.sequence(),
        bytes.to_vec(),
    )?)
}

fn decode_yuy2(frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
    let width = frame.dimensions().width() as usize;
    let height = frame.dimensions().height() as usize;
    let row_stride = frame.row_stride();
    let raw = frame.pixels()?;
    let convert = YuvToRgb::new(frame);

    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let row = &raw[y * row_stride..y * row_stride + width * 2];
        let (pairs, remainder) = row.as_chunks::<4>();
        for &[y0, cb, y1, cr] in pairs {
            let [r0, g0, b0] = convert.rgb(y0, cb, cr);
            let [r1, g1, b1] = convert.rgb(y1, cb, cr);
            rgba.extend_from_slice(&[r0, g0, b0, 255, r1, g1, b1, 255]);
        }
        if let Some(&luma) = remainder.first() {
            let [red, green, blue] = convert.rgb(luma, 128, 128);
            rgba.extend_from_slice(&[red, green, blue, 255]);
        }
    }
    packed_rgba(frame, rgba)
}

fn decode_i420(frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
    let width = frame.dimensions().width() as usize;
    let height = frame.dimensions().height() as usize;
    let (row, chroma_row) = (frame.row_stride(), frame.chroma_stride());
    let chroma_len = chroma_row * height.div_ceil(2);
    let raw = frame.pixels()?;
    let convert = YuvToRgb::new(frame);

    let (y_plane, chroma) = raw.split_at(row * height);
    let (u_plane, v_plane) = chroma.split_at(chroma_len);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let luma = y_plane[y * row + x];
            let uv_idx = (y / 2) * chroma_row + (x / 2);
            let [red, green, blue] = convert.rgb(luma, u_plane[uv_idx], v_plane[uv_idx]);
            rgba.extend_from_slice(&[red, green, blue, 255]);
        }
    }
    packed_rgba(frame, rgba)
}

fn decode_nv12(frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
    let width = frame.dimensions().width() as usize;
    let height = frame.dimensions().height() as usize;
    let (row, chroma_row) = (frame.row_stride(), frame.chroma_stride());
    let raw = frame.pixels()?;
    let convert = YuvToRgb::new(frame);

    let (y_plane, uv_plane) = raw.split_at(row * height);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let luma = y_plane[y * row + x];
            let uv_idx = (y / 2) * chroma_row + (x / 2) * 2;
            let [red, green, blue] = convert.rgb(luma, uv_plane[uv_idx], uv_plane[uv_idx + 1]);
            rgba.extend_from_slice(&[red, green, blue, 255]);
        }
    }
    packed_rgba(frame, rgba)
}

fn decode_mjpeg(frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
    let expected = frame.dimensions();
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(frame.pixels()?), options);
    decoder
        .decode_headers()
        .map_err(|err| ImportError::Jpeg(ErrorCause::new(err)))?;
    let actual = decoder.dimensions().unwrap_or_default();
    if actual != (expected.width() as usize, expected.height() as usize) {
        return Err(ImportError::JpegSize { expected, actual });
    }
    let rgba = decoder
        .decode()
        .map_err(|err| ImportError::Jpeg(ErrorCause::new(err)))?;
    packed_rgba(frame, rgba)
}

fn packed_rgba(frame: &CapturedFrame<'_>, rgba: Vec<u8>) -> Result<VideoFrame, ImportError> {
    Ok(VideoFrame::packed(
        frame.dimensions(),
        PixelFormat::Rgba8,
        frame.timestamp_ns(),
        frame.sequence(),
        rgba,
    )?)
}

struct YuvToRgb {
    luma_offset: i32,
    luma_scale: i32,
    chroma: [i32; 4],
}

impl YuvToRgb {
    fn new(frame: &CapturedFrame<'_>) -> Self {
        let range = frame.yuv_range();
        let (luma_offset, luma_scale) = match range {
            YuvRange::Limited => (16, 298),
            YuvRange::Full => (0, 256),
        };
        let chroma = match (frame.yuv_matrix(), range) {
            (YuvMatrix::Bt601, YuvRange::Limited) => [409, -100, -208, 516],
            (YuvMatrix::Bt709, YuvRange::Limited) => [459, -55, -136, 541],
            (YuvMatrix::Bt601, YuvRange::Full) => [359, -88, -183, 454],
            (YuvMatrix::Bt709, YuvRange::Full) => [403, -48, -120, 475],
        };
        Self {
            luma_offset,
            luma_scale,
            chroma,
        }
    }

    fn rgb(&self, luma: u8, cb: u8, cr: u8) -> [u8; 3] {
        let scaled = self.luma_scale * (i32::from(luma) - self.luma_offset) + 128;
        let chroma_blue = i32::from(cb) - 128;
        let chroma_red = i32::from(cr) - 128;
        let [red_scale, green_from_blue, green_from_red, blue_scale] = self.chroma;
        let red = (scaled + red_scale * chroma_red) >> 8;
        let green = (scaled + green_from_blue * chroma_blue + green_from_red * chroma_red) >> 8;
        let blue = (scaled + blue_scale * chroma_blue) >> 8;

        [clamp_u8(red), clamp_u8(green), clamp_u8(blue)]
    }
}

fn clamp_u8(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsFd;

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::yuy2(CaptureFormat::Yuy2, &[100, 91, 120, 162, 100, 91, 120, 162])]
    #[case::i420(CaptureFormat::I420, &[100, 120, 100, 120, 91, 162])]
    #[case::nv12(CaptureFormat::Nv12, &[100, 120, 100, 120, 91, 162])]
    fn raw_yuv_uses_the_bt709_matrix_and_sample_range(
        #[case] format: CaptureFormat,
        #[case] raw: &[u8],
        #[values(YuvRange::Limited, YuvRange::Full)] range: YuvRange,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let size = Dimensions::new(2, 2)?;
        let captured = CapturedFrame::new(size, format, raw, 0, 10, 1)
            .with_yuv_matrix(YuvMatrix::Bt709)
            .with_yuv_range(range);
        let pixels = match range {
            YuvRange::Limited => [159, 88, 20, 255, 182, 111, 43, 255],
            YuvRange::Full => [154, 91, 31, 255, 174, 111, 51, 255],
        };

        assert_eq!(
            CpuImporter.import(&captured)?,
            VideoFrame::packed(size, PixelFormat::Rgba8, 10, 1, pixels.repeat(2))?
        );
        Ok(())
    }

    #[test]
    fn yuy2_neutral_grey_becomes_grey_rgba() -> Result<(), Box<dyn std::error::Error>> {
        let yuy2 = [126u8, 128, 126, 128];
        let captured =
            CapturedFrame::new(Dimensions::new(2, 1)?, CaptureFormat::Yuy2, &yuy2, 4, 10, 1);

        let frame = CpuImporter.import(&captured)?;

        assert_eq!(
            frame,
            VideoFrame::packed(
                Dimensions::new(2, 1)?,
                PixelFormat::Rgba8,
                10,
                1,
                vec![128, 128, 128, 255, 128, 128, 128, 255]
            )?
        );
        Ok(())
    }

    #[rstest]
    #[case::i420(CaptureFormat::I420)]
    #[case::nv12(CaptureFormat::Nv12)]
    fn uniform_white_yuv_420_becomes_white_rgba(
        #[case] format: CaptureFormat,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = [235u8, 235, 235, 235, 128, 128];
        let captured = CapturedFrame::new(Dimensions::new(2, 2)?, format, &raw, 0, 0, 1);

        let frame = CpuImporter.import(&captured)?;

        assert_eq!(
            frame,
            VideoFrame::packed(
                Dimensions::new(2, 2)?,
                PixelFormat::Rgba8,
                0,
                1,
                vec![255; 16]
            )?
        );
        Ok(())
    }

    /// A 4x2 frame in `format`, with each row of the first plane padded to
    /// `stride` bytes and the chroma rows padded as V4L2 pads them: NV12's
    /// chroma plane has the same stride, and I420's chroma planes have half.
    fn planar_4x2(format: CaptureFormat, stride: usize) -> Vec<u8> {
        let luma = [[16u8, 60, 120, 235], [40, 90, 150, 200]];
        let blue = [100u8, 200];
        let red = [180u8, 50];
        let pad = |row: &[u8], len: usize| {
            let mut padded = row.to_vec();
            padded.resize(len, 0xee);
            padded
        };
        let mut bytes = Vec::new();
        for row in luma {
            bytes.extend(pad(&row, stride.max(4)));
        }
        if format == CaptureFormat::Nv12 {
            let interleaved = [blue[0], red[0], blue[1], red[1]];
            bytes.extend(pad(&interleaved, stride.max(4)));
        } else {
            let chroma_stride = if stride == 0 { 2 } else { stride / 2 };
            bytes.extend(pad(&blue, chroma_stride));
            bytes.extend(pad(&red, chroma_stride));
        }
        bytes
    }

    #[rstest]
    #[case::nv12(CaptureFormat::Nv12)]
    #[case::i420(CaptureFormat::I420)]
    fn padded_yuv_420_rows_give_the_packed_frame(
        #[case] format: CaptureFormat,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dimensions = Dimensions::new(4, 2)?;
        let packed = planar_4x2(format, 0);
        let padded = planar_4x2(format, 8);

        let expected =
            CpuImporter.import(&CapturedFrame::new(dimensions, format, &packed, 0, 0, 1))?;
        let actual =
            CpuImporter.import(&CapturedFrame::new(dimensions, format, &padded, 8, 0, 1))?;

        assert_eq!(actual, expected);
        Ok(())
    }

    #[rstest]
    #[case::rgbx(CaptureFormat::Rgbx, PixelFormat::Rgba8)]
    #[case::bgrx(CaptureFormat::Bgrx, PixelFormat::Bgra8)]
    fn padded_rgb_keeps_its_bytes_and_stride(
        #[case] format: CaptureFormat,
        #[case] expected: PixelFormat,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = [1u8, 2, 3, 4, 9, 9, 5, 6, 7, 8, 9, 9];
        let captured = CapturedFrame::new(Dimensions::new(1, 2)?, format, &raw, 6, 0, 1);

        let frame = CpuImporter.import(&captured)?;

        assert_eq!(
            frame,
            VideoFrame::new(Dimensions::new(1, 2)?, expected, 6, 0, 1, raw.to_vec())?
        );
        Ok(())
    }

    #[test]
    fn the_cpu_importer_reads_only_mapped_buffers() -> Result<(), Box<dyn std::error::Error>> {
        let file = std::fs::File::open("/dev/null")?;
        let plane = DmaBufPlane::new(file.as_fd(), 0, 12);
        let captured =
            CapturedFrame::from_dma_buf(Dimensions::new(2, 2)?, CaptureFormat::Rgb, plane, 0, 0, 1);

        assert_matches!(
            (CpuImporter.accepts_dma_buf(), CpuImporter.import(&captured)),
            (false, Err(ImportError::NotMapped))
        );
        Ok(())
    }

    #[test]
    fn short_dma_bufs_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let file = std::fs::File::open("/dev/null")?;
        let plane = DmaBufPlane::new(file.as_fd(), 0, 11);
        let captured =
            CapturedFrame::from_dma_buf(Dimensions::new(2, 2)?, CaptureFormat::Rgb, plane, 0, 0, 1);

        assert_eq!(
            captured.used_len(),
            Err(ImportError::BufferTooSmall {
                format: CaptureFormat::Rgb,
                actual: 11,
                required: 12
            })
        );
        Ok(())
    }

    #[rstest]
    #[case::rgb(CaptureFormat::Rgb, 5, 6)]
    #[case::bgrx(CaptureFormat::Bgrx, 4, 8)]
    #[case::yuy2(CaptureFormat::Yuy2, 2, 4)]
    fn strides_shorter_than_a_row_are_rejected(
        #[case] format: CaptureFormat,
        #[case] stride: usize,
        #[case] min_stride: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = vec![0; 64];
        let captured = CapturedFrame::new(Dimensions::new(2, 2)?, format, &raw, stride, 0, 1);

        assert_matches!(
            CpuImporter.import(&captured),
            Err(ImportError::StrideTooSmall { format: rejected, stride: got, min_stride: needed })
                if rejected == format && got == stride && needed == min_stride
        );
        Ok(())
    }

    #[rstest]
    #[case::rgb(CaptureFormat::Rgb, 6, 5)]
    #[case::yuy2(CaptureFormat::Yuy2, 4, 3)]
    #[case::nv12(CaptureFormat::Nv12, 4, 3)]
    #[case::mjpeg(CaptureFormat::Mjpeg, 1, 0)]
    fn short_buffers_are_rejected(
        #[case] format: CaptureFormat,
        #[case] required: usize,
        #[case] actual: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = vec![0; actual];
        let captured = CapturedFrame::new(Dimensions::new(2, 1)?, format, &raw, 0, 0, 1);

        assert_matches!(
            CpuImporter.import(&captured),
            Err(ImportError::BufferTooSmall { format: rejected, actual: got, required: needed })
                if rejected == format && got == actual && needed == required
        );
        Ok(())
    }

    /// A JPEG of `width` by `height` pixels in one colour, encoded at the
    /// highest quality with the chroma subsampling of `sampling`.
    fn jpeg(
        width: u16,
        height: u16,
        colour: [u8; 3],
        sampling: jpeg_encoder::SamplingFactor,
    ) -> Result<Vec<u8>, jpeg_encoder::EncodingError> {
        let pixels = colour.repeat(usize::from(width) * usize::from(height));
        let mut jpeg = Vec::new();
        let mut encoder = jpeg_encoder::Encoder::new(&mut jpeg, 100);
        encoder.set_sampling_factor(sampling);
        encoder.encode(&pixels, width, height, jpeg_encoder::ColorType::Rgb)?;
        Ok(jpeg)
    }

    #[rstest]
    #[case::subsampled_422(jpeg_encoder::SamplingFactor::R_4_2_2)]
    #[case::subsampled_420(jpeg_encoder::SamplingFactor::R_4_2_0)]
    fn mjpeg_frames_decode_into_packed_rgba(
        #[case] sampling: jpeg_encoder::SamplingFactor,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let colour = [200, 60, 30];
        let jpeg = jpeg(32, 16, colour, sampling)?;
        let captured = CapturedFrame::new(
            Dimensions::new(32, 16)?,
            CaptureFormat::Mjpeg,
            &jpeg,
            0,
            10,
            3,
        );

        let frame = CpuImporter.import(&captured)?;
        let largest_error = frame
            .data()?
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|pixel| {
                colour
                    .iter()
                    .chain(&[255])
                    .zip(pixel)
                    .map(|(expected, actual)| expected.abs_diff(*actual))
            })
            .max();

        assert_eq!(
            (
                frame.dimensions(),
                frame.format(),
                frame.timestamp_ns(),
                frame.sequence(),
                largest_error.is_some_and(|error| error <= 3)
            ),
            (Dimensions::new(32, 16)?, PixelFormat::Rgba8, 10, 3, true)
        );
        Ok(())
    }

    #[test]
    fn mjpeg_frames_of_another_size_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let jpeg = jpeg(16, 16, [0, 0, 0], jpeg_encoder::SamplingFactor::R_4_2_0)?;
        let captured = CapturedFrame::new(
            Dimensions::new(32, 16)?,
            CaptureFormat::Mjpeg,
            &jpeg,
            0,
            0,
            1,
        );

        assert_eq!(
            CpuImporter.import(&captured),
            Err(ImportError::JpegSize {
                expected: Dimensions::new(32, 16)?,
                actual: (16, 16),
            })
        );
        Ok(())
    }

    #[test]
    fn corrupt_mjpeg_frames_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let corrupt = [0xff, 0xd8, 0xff, 0x00, 0x12, 0x34];
        let captured = CapturedFrame::new(
            Dimensions::new(16, 16)?,
            CaptureFormat::Mjpeg,
            &corrupt,
            0,
            0,
            1,
        );

        assert_matches!(CpuImporter.import(&captured), Err(ImportError::Jpeg(_)));
        Ok(())
    }
}
