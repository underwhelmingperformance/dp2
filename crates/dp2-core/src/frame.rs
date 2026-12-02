// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    any::Any,
    fmt,
    num::NonZeroU32,
    sync::{Arc, OnceLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::{ErrorCause, FrameError};

/// The nominal rate of a video stream, in frames per second, as a fraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrameRate {
    numerator: NonZeroU32,
    denominator: NonZeroU32,
}

impl FrameRate {
    /// Creates the rate `numerator / denominator`, or returns `None` if
    /// either is zero. PipeWire writes a variable rate as `0/1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FrameRate;
    ///
    /// assert_eq!(
    ///     FrameRate::new(30_000, 1001).map(FrameRate::per_second),
    ///     Some(30_000.0 / 1001.0)
    /// );
    /// assert_eq!(FrameRate::new(0, 1), None);
    /// ```
    #[must_use]
    pub const fn new(numerator: u32, denominator: u32) -> Option<Self> {
        match (NonZeroU32::new(numerator), NonZeroU32::new(denominator)) {
            (Some(numerator), Some(denominator)) => Some(Self {
                numerator,
                denominator,
            }),
            _ => None,
        }
    }

    /// Creates a rate of `fps` frames per second.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroU32;
    ///
    /// use dp2_core::FrameRate;
    ///
    /// let fps = NonZeroU32::new(15).expect("15 is not zero");
    /// assert_eq!(Some(FrameRate::whole(fps)), FrameRate::new(15, 1));
    /// ```
    #[must_use]
    pub const fn whole(fps: NonZeroU32) -> Self {
        Self {
            numerator: fps,
            denominator: NonZeroU32::MIN,
        }
    }

    /// Returns the numerator of the fraction.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FrameRate;
    ///
    /// assert_eq!(
    ///     FrameRate::new(30_000, 1001).map(FrameRate::numerator),
    ///     Some(30_000)
    /// );
    /// ```
    #[must_use]
    pub const fn numerator(self) -> u32 {
        self.numerator.get()
    }

    /// Returns the denominator of the fraction.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FrameRate;
    ///
    /// assert_eq!(
    ///     FrameRate::new(30_000, 1001).map(FrameRate::denominator),
    ///     Some(1001)
    /// );
    /// ```
    #[must_use]
    pub const fn denominator(self) -> u32 {
        self.denominator.get()
    }

    /// Returns the time between consecutive frames.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_core::FrameRate;
    ///
    /// assert_eq!(
    ///     FrameRate::new(25, 1).map(FrameRate::frame_interval),
    ///     Some(Duration::from_millis(40))
    /// );
    /// ```
    #[must_use]
    pub const fn frame_interval(self) -> Duration {
        let nanos = 1_000_000_000 * self.denominator.get() as u64 / self.numerator.get() as u64;
        Duration::from_nanos(nanos)
    }

    /// Returns the rate in frames per second.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FrameRate;
    ///
    /// assert_eq!(FrameRate::new(30, 1).map(FrameRate::per_second), Some(30.0));
    /// ```
    #[must_use]
    pub fn per_second(self) -> f64 {
        f64::from(self.numerator.get()) / f64::from(self.denominator.get())
    }
}

/// Non-zero video frame dimensions in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dimensions {
    width: u32,
    height: u32,
}

impl Dimensions {
    /// One pixel.
    pub(crate) const ONE: Self = Self {
        width: 1,
        height: 1,
    };

    /// Creates validated non-zero frame dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ZeroDimension`] if either `width` or `height` is
    /// zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    ///
    /// let dims = Dimensions::new(640, 480)?;
    /// assert_eq!(dims.width(), 640);
    /// assert_eq!(dims.height(), 480);
    /// assert_eq!(dims.pixel_count(), 307_200);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub const fn new(width: u32, height: u32) -> Result<Self, FrameError> {
        if width == 0 || height == 0 {
            return Err(FrameError::ZeroDimension { width, height });
        }

        Ok(Self { width, height })
    }

    /// Returns the frame width in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    ///
    /// let dims = Dimensions::new(320, 240)?;
    /// assert_eq!(dims.width(), 320);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Returns the frame height in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    ///
    /// let dims = Dimensions::new(320, 240)?;
    /// assert_eq!(dims.height(), 240);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// Returns the total number of pixels (`width * height`).
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Dimensions;
    ///
    /// let dims = Dimensions::new(4, 3)?;
    /// assert_eq!(dims.pixel_count(), 12);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn pixel_count(self) -> usize {
        (self.width as usize) * (self.height as usize)
    }
}

/// Supported interleaved 8-bit pixel layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PixelFormat {
    /// 4 bytes per pixel: red, green, blue, alpha.
    Rgba8,
    /// 4 bytes per pixel: blue, green, red, alpha.
    Bgra8,
    /// 3 bytes per pixel: red, green, blue.
    Rgb8,
    /// 3 bytes per pixel: blue, green, red.
    Bgr8,
}

impl PixelFormat {
    /// Returns the byte width of one pixel in this format.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::PixelFormat;
    ///
    /// assert_eq!(PixelFormat::Rgba8.bytes_per_pixel(), 4);
    /// assert_eq!(PixelFormat::Rgb8.bytes_per_pixel(), 3);
    /// ```
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 | Self::Bgra8 => 4,
            Self::Rgb8 | Self::Bgr8 => 3,
        }
    }
}

/// Pixels that live on a device, such as a buffer on a GPU. The crate that
/// implements this trait downcasts frames through [`DeviceFrame::as_any`] to
/// use the pixels where they are, and everything else reads them through
/// [`VideoFrame::data`].
pub trait DeviceFrame: Send + Sync + fmt::Debug {
    /// The frame's size.
    fn dimensions(&self) -> Dimensions;

    /// The layout of the pixels.
    fn format(&self) -> PixelFormat;

    /// Copies the pixels into host memory, tightly packed in
    /// [`DeviceFrame::format`].
    ///
    /// # Errors
    ///
    /// Returns the device's error if the copy fails.
    fn download(&self) -> Result<Vec<u8>, ErrorCause>;

    /// Borrows tightly packed pixels in [`DeviceFrame::format`] when the
    /// host can read the device's memory. Otherwise returns `None`.
    ///
    /// # Errors
    ///
    /// Returns the device's error if its mapped pixels cannot be read.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DeviceFrame, Dimensions, PixelFormat, testing::FakeDeviceFrame};
    ///
    /// let device = FakeDeviceFrame::new(Dimensions::new(1, 1)?, PixelFormat::Rgb8, vec![1, 2, 3]);
    /// assert!(device.mapped_bytes()?.is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn mapped_bytes(&self) -> Result<Option<&[u8]>, ErrorCause> {
        Ok(None)
    }

    /// The frame as [`Any`], for downcasting to the implementing type.
    fn as_any(&self) -> &dyn Any;

    /// A smaller copy of the frame, which previews read in place of the
    /// frame when it is at least as wide as the preview, so a preview
    /// downloads only the copy. Frames without one return `None`.
    fn thumbnail(&self) -> Option<Arc<dyn DeviceFrame>> {
        None
    }
}

/// Where a frame's pixels are.
#[derive(Debug, Clone)]
enum Pixels {
    /// Rows of `stride` bytes in host memory.
    Host { stride: usize, data: Vec<u8> },
    /// Pixels on a device, with a packed copy if the host had to download them.
    Device {
        frame: Arc<dyn DeviceFrame>,
        host: OnceLock<Vec<u8>>,
    },
}

impl PartialEq for Pixels {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Host { stride, data },
                Self::Host {
                    stride: other_stride,
                    data: other_data,
                },
            ) => stride == other_stride && data == other_data,
            (Self::Device { frame, .. }, Self::Device { frame: other, .. }) => {
                std::ptr::addr_eq(Arc::as_ptr(frame), Arc::as_ptr(other))
            }
            (Self::Host { .. }, Self::Device { .. }) | (Self::Device { .. }, Self::Host { .. }) => {
                false
            }
        }
    }
}

impl Eq for Pixels {}

/// A decoded video frame, in host memory or on a device. Two frames on a
/// device are equal only when they share the same [`DeviceFrame`].
#[derive(Debug, Clone, Eq)]
pub struct VideoFrame {
    dimensions: Dimensions,
    format: PixelFormat,
    timestamp_ns: u64,
    sequence: u64,
    pixels: Pixels,
    source_generation: Option<crate::source_state::SourceGeneration>,
}

impl PartialEq for VideoFrame {
    fn eq(&self, other: &Self) -> bool {
        self.dimensions == other.dimensions
            && self.format == other.format
            && self.timestamp_ns == other.timestamp_ns
            && self.sequence == other.sequence
            && self.pixels == other.pixels
    }
}

impl VideoFrame {
    pub(crate) const fn source_generation(&self) -> Option<crate::source_state::SourceGeneration> {
        self.source_generation
    }

    pub(crate) fn with_source_generation(
        mut self,
        generation: crate::source_state::SourceGeneration,
    ) -> Self {
        self.source_generation = Some(generation);
        self
    }

    /// Creates a video frame with an explicit row stride.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::StrideTooSmall`] if `stride` is narrower than one
    /// packed row, or [`FrameError::BufferTooSmall`] if `data` cannot
    /// contain `height` rows of `stride` bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(2, 2)?;
    /// let frame = VideoFrame::new(dims, PixelFormat::Rgb8, 8, 1_000, 1, vec![0; 16])?;
    /// assert_eq!(frame.stride(), 8);
    /// assert_eq!(frame.sequence(), 1);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn new(
        dimensions: Dimensions,
        format: PixelFormat,
        stride: usize,
        timestamp_ns: u64,
        sequence: u64,
        data: Vec<u8>,
    ) -> Result<Self, FrameError> {
        let min_stride = (dimensions.width() as usize) * format.bytes_per_pixel();
        if stride < min_stride {
            return Err(FrameError::StrideTooSmall { stride, min_stride });
        }

        let expected = stride * (dimensions.height() as usize);
        if data.len() < expected {
            return Err(FrameError::BufferTooSmall {
                actual: data.len(),
                expected,
            });
        }

        Ok(Self {
            dimensions,
            format,
            timestamp_ns,
            sequence,
            pixels: Pixels::Host { stride, data },
            source_generation: None,
        })
    }

    /// Creates a frame whose pixels stay on a device until something reads
    /// them.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame, testing::FakeDeviceFrame};
    ///
    /// let device = FakeDeviceFrame::new(Dimensions::new(1, 1)?, PixelFormat::Rgb8, vec![1, 2, 3]);
    /// let frame = VideoFrame::on_device(Arc::new(device), 0, 1);
    /// assert_eq!(frame.data()?, &[1, 2, 3]);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn on_device(frame: Arc<dyn DeviceFrame>, timestamp_ns: u64, sequence: u64) -> Self {
        Self {
            dimensions: frame.dimensions(),
            format: frame.format(),
            timestamp_ns,
            sequence,
            pixels: Pixels::Device {
                frame,
                host: OnceLock::new(),
            },
            source_generation: None,
        }
    }

    /// The frame's pixels on a device, or `None` for a frame in host
    /// memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 0, vec![0; 3])?;
    /// assert!(frame.device().is_none());
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn device(&self) -> Option<&dyn DeviceFrame> {
        match &self.pixels {
            Pixels::Host { .. } => None,
            Pixels::Device { frame, .. } => Some(frame.as_ref()),
        }
    }

    /// Creates a tightly packed video frame whose stride equals `width *
    /// bytes_per_pixel`.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::BufferTooSmall`] if `data` is shorter than a
    /// packed frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(2, 1)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Rgba8, 0, 0, vec![255; 8])?;
    /// assert_eq!(frame.stride(), 8);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn packed(
        dimensions: Dimensions,
        format: PixelFormat,
        timestamp_ns: u64,
        sequence: u64,
        data: Vec<u8>,
    ) -> Result<Self, FrameError> {
        let stride = (dimensions.width() as usize) * format.bytes_per_pixel();
        Self::new(dimensions, format, stride, timestamp_ns, sequence, data)
    }

    /// Returns the frame dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(2, 2)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 0, vec![0; 12])?;
    /// assert_eq!(frame.dimensions(), dims);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// Returns the frame pixel format.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Bgra8, 0, 0, vec![0; 4])?;
    /// assert_eq!(frame.format(), PixelFormat::Bgra8);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    /// Returns the row stride in bytes. The pixels of a frame on a device
    /// are tightly packed when [`VideoFrame::data`] reads them.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(2, 1)?;
    /// let frame = VideoFrame::new(dims, PixelFormat::Rgb8, 8, 0, 0, vec![0; 8])?;
    /// assert_eq!(frame.stride(), 8);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn stride(&self) -> usize {
        match &self.pixels {
            Pixels::Host { stride, .. } => *stride,
            Pixels::Device { .. } => {
                (self.dimensions.width() as usize) * self.format.bytes_per_pixel()
            }
        }
    }

    /// Returns the capture timestamp in nanoseconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Rgb8, 42_000, 0, vec![0; 3])?;
    /// assert_eq!(frame.timestamp_ns(), 42_000);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn timestamp_ns(&self) -> u64 {
        self.timestamp_ns
    }

    /// Returns the monotonically increasing frame sequence number.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 7, vec![0; 3])?;
    /// assert_eq!(frame.sequence(), 7);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the raw pixel buffer. For a device frame, this borrows the
    /// mapped pixels when available or downloads and caches a copy.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::DownloadFailed`] if reading the device's pixels
    /// fails. A later call tries again.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 0, vec![1, 2, 3])?;
    /// assert_eq!(frame.data()?, &[1, 2, 3]);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn data(&self) -> Result<&[u8], FrameError> {
        match &self.pixels {
            Pixels::Host { data, .. } => Ok(data),
            Pixels::Device { frame, host } => {
                if let Some(bytes) = host.get() {
                    return Ok(bytes);
                }
                if let Some(bytes) = frame.mapped_bytes().map_err(FrameError::DownloadFailed)? {
                    return Ok(bytes);
                }
                let bytes = frame.download().map_err(FrameError::DownloadFailed)?;
                Ok(host.get_or_init(|| bytes))
            }
        }
    }

    /// Converts the frame into a tightly packed `Rgb8` byte vector.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::DownloadFailed`] if the frame is on a device
    /// that cannot copy its pixels into host memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = VideoFrame::packed(dims, PixelFormat::Bgra8, 0, 0, vec![30, 20, 10, 255])?;
    /// assert_eq!(frame.to_rgb8()?, vec![10, 20, 30]);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn to_rgb8(&self) -> Result<Vec<u8>, FrameError> {
        let data = self.data()?;
        let stride = self.stride();
        let width = self.dimensions.width() as usize;
        let height = self.dimensions.height() as usize;
        let bpp = self.format.bytes_per_pixel();
        let mut out = Vec::with_capacity(width * height * 3);

        for y in 0..height {
            let row = &data[y * stride..y * stride + width * bpp];
            for pixel in row.chunks_exact(bpp) {
                match self.format {
                    PixelFormat::Rgba8 | PixelFormat::Rgb8 => {
                        out.extend_from_slice(&[pixel[0], pixel[1], pixel[2]]);
                    }
                    PixelFormat::Bgra8 | PixelFormat::Bgr8 => {
                        out.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
                    }
                }
            }
        }

        Ok(out)
    }

    /// Builds a tightly packed frame in `format` from tightly packed `Rgb8`
    /// pixels.
    ///
    /// Alpha channels in 4-byte formats are filled with `255`.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::BufferTooSmall`] if `rgb` contains fewer than
    /// `dimensions.pixel_count() * 3` bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let frame = VideoFrame::from_rgb8(dims, PixelFormat::Bgra8, 10, 2, &[10, 20, 30])?;
    /// assert_eq!(frame.data()?, &[30, 20, 10, 255]);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn from_rgb8(
        dimensions: Dimensions,
        format: PixelFormat,
        timestamp_ns: u64,
        sequence: u64,
        rgb: &[u8],
    ) -> Result<Self, FrameError> {
        let expected_rgb = dimensions.pixel_count() * 3;
        if rgb.len() < expected_rgb {
            return Err(FrameError::BufferTooSmall {
                actual: rgb.len(),
                expected: expected_rgb,
            });
        }

        let mut data = Vec::with_capacity(dimensions.pixel_count() * format.bytes_per_pixel());
        let (pixels, _) = rgb[..expected_rgb].as_chunks::<3>();
        for pixel in pixels {
            match format {
                PixelFormat::Rgba8 => data.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]),
                PixelFormat::Bgra8 => data.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]),
                PixelFormat::Rgb8 => data.extend_from_slice(&[pixel[0], pixel[1], pixel[2]]),
                PixelFormat::Bgr8 => data.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]),
            }
        }

        Self::packed(dimensions, format, timestamp_ns, sequence, data)
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::testing::{FakeDeviceFrame, FakeDownloadError};

    #[rstest]
    #[case::zero_width(0, 10)]
    #[case::zero_height(10, 0)]
    #[case::both_zero(0, 0)]
    fn dimensions_rejects_zero(#[case] width: u32, #[case] height: u32) {
        assert_matches!(
            Dimensions::new(width, height),
            Err(FrameError::ZeroDimension { .. })
        );
    }

    #[test]
    fn stride_and_buffer_validation() -> Result<(), FrameError> {
        let dims = Dimensions::new(2, 2)?;
        assert_matches!(
            VideoFrame::new(dims, PixelFormat::Rgba8, 4, 0, 0, vec![0; 16]),
            Err(FrameError::StrideTooSmall {
                stride: 4,
                min_stride: 8
            })
        );
        assert_matches!(
            VideoFrame::new(dims, PixelFormat::Rgba8, 8, 0, 0, vec![0; 12]),
            Err(FrameError::BufferTooSmall {
                actual: 12,
                expected: 16
            })
        );
        Ok(())
    }

    #[rstest]
    #[case::rgba(PixelFormat::Rgba8, vec![10, 20, 30, 255])]
    #[case::bgra(PixelFormat::Bgra8, vec![30, 20, 10, 255])]
    #[case::rgb(PixelFormat::Rgb8, vec![10, 20, 30])]
    #[case::bgr(PixelFormat::Bgr8, vec![30, 20, 10])]
    fn rgb8_round_trip(
        #[case] format: PixelFormat,
        #[case] expected_bytes: Vec<u8>,
    ) -> Result<(), FrameError> {
        let dims = Dimensions::new(1, 1)?;
        let frame = VideoFrame::from_rgb8(dims, format, 123, 4, &[10, 20, 30])?;
        assert_eq!(
            (frame.data()?, frame.to_rgb8()?),
            (expected_bytes.as_slice(), vec![10, 20, 30])
        );
        Ok(())
    }

    /// A device frame with one BGRA pixel per test.
    fn bgra_device_frame() -> Result<Arc<FakeDeviceFrame>, FrameError> {
        Ok(Arc::new(FakeDeviceFrame::new(
            Dimensions::new(2, 1)?,
            PixelFormat::Bgra8,
            vec![30, 20, 10, 255, 3, 2, 1, 255],
        )))
    }

    #[test]
    fn device_frames_download_once() -> Result<(), FrameError> {
        let device = bgra_device_frame()?;
        let frame = VideoFrame::on_device(device.clone(), 5, 6);

        let read = (
            frame.dimensions(),
            frame.format(),
            frame.stride(),
            frame.timestamp_ns(),
            frame.sequence(),
            frame.data()?.to_vec(),
            frame.to_rgb8()?,
            device.downloads(),
        );

        assert_eq!(
            read,
            (
                Dimensions::new(2, 1)?,
                PixelFormat::Bgra8,
                8,
                5,
                6,
                vec![30, 20, 10, 255, 3, 2, 1, 255],
                vec![10, 20, 30, 1, 2, 3],
                1
            )
        );
        Ok(())
    }

    #[derive(Debug)]
    struct MappedFrame {
        dimensions: Dimensions,
        pixels: [u8; 4],
    }

    impl DeviceFrame for MappedFrame {
        fn dimensions(&self) -> Dimensions {
            self.dimensions
        }

        fn format(&self) -> PixelFormat {
            PixelFormat::Rgba8
        }

        fn download(&self) -> Result<Vec<u8>, ErrorCause> {
            Err(ErrorCause::new(FakeDownloadError))
        }

        fn mapped_bytes(&self) -> Result<Option<&[u8]>, ErrorCause> {
            Ok(Some(&self.pixels))
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn reads_mapped_device_pixels_without_downloading() -> Result<(), FrameError> {
        let device = Arc::new(MappedFrame {
            dimensions: Dimensions::new(1, 1)?,
            pixels: [10, 20, 30, 255],
        });
        let frame = VideoFrame::on_device(device.clone(), 5, 6);
        let pixels = frame.data()?;

        assert_eq!(
            (pixels, std::ptr::eq(pixels, device.pixels.as_slice())),
            ([10, 20, 30, 255].as_slice(), true)
        );
        Ok(())
    }

    #[test]
    fn failed_downloads_are_retried() -> Result<(), FrameError> {
        let device = Arc::new(FakeDeviceFrame::failing(
            Dimensions::new(1, 1)?,
            PixelFormat::Rgba8,
        ));
        let frame = VideoFrame::on_device(device.clone(), 0, 0);

        assert_matches!(frame.data(), Err(FrameError::DownloadFailed(_)));
        assert_matches!(frame.data(), Err(FrameError::DownloadFailed(_)));
        assert_eq!(device.downloads(), 2);
        Ok(())
    }

    #[test]
    fn device_frames_are_equal_only_to_the_same_device_frame() -> Result<(), FrameError> {
        let device = bgra_device_frame()?;
        let frame = VideoFrame::on_device(device.clone(), 0, 0);
        let same = VideoFrame::on_device(device, 0, 0);
        let copy = VideoFrame::on_device(bgra_device_frame()?, 0, 0);
        let host = VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Bgra8,
            0,
            0,
            vec![30, 20, 10, 255, 3, 2, 1, 255],
        )?;

        assert_eq!(
            (frame == same, frame == copy, frame == host),
            (true, false, false)
        );
        Ok(())
    }

    #[test]
    fn device_frames_return_their_device_pixels() -> Result<(), FrameError> {
        let device = bgra_device_frame()?;
        let frame = VideoFrame::on_device(device.clone(), 0, 0);
        let host = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 0, vec![0; 3])?;

        let found = frame
            .device()
            .and_then(|pixels| pixels.as_any().downcast_ref::<FakeDeviceFrame>())
            .map(|pixels| std::ptr::eq(pixels, Arc::as_ptr(&device)));

        assert_eq!((found, host.device().is_none()), (Some(true), true));
        Ok(())
    }

    #[test]
    fn to_rgb8_respects_row_padding() -> Result<(), FrameError> {
        let dims = Dimensions::new(2, 2)?;
        let data = vec![
            1, 2, 3, 4, 5, 6, 99, 99, // row 0 with 2 padding bytes
            7, 8, 9, 10, 11, 12, 88, 88, // row 1 with 2 padding bytes
        ];
        let frame = VideoFrame::new(dims, PixelFormat::Rgb8, 8, 0, 0, data)?;
        assert_eq!(
            frame.to_rgb8()?,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        );
        Ok(())
    }
}
