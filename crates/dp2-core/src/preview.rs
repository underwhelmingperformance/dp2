// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fmt,
    num::NonZeroU32,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crate::{
    ChangeNotifier, ChangeSubscription, DeviceFrame, Dimensions, FrameError, PixelFormat,
    SinkError, VideoFrame, VideoSink,
};

/// The point in the pipeline that a preview shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum PreviewStage {
    /// The frames that the source delivers.
    Input,
    /// The frames that the virtual camera publishes.
    Output,
}

/// A published preview node and the sink that keeps it open.
pub struct PreviewOutput {
    /// The node's PipeWire object serial.
    pub serial: u64,
    /// The sink that sends frames to the node.
    pub sink: Box<dyn VideoSink>,
}

/// Opens a video stream for a stage of the preview.
pub trait PreviewOutputFactory: Send + Sync {
    /// Opens the stream for `stage` at `dimensions`.
    ///
    /// # Errors
    ///
    /// Returns a sink error if the node could not be published.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{Dimensions, PreviewOutput, PreviewOutputFactory, PreviewStage};
    /// fn open(
    ///     factory: &dyn PreviewOutputFactory,
    /// ) -> Result<PreviewOutput, Box<dyn std::error::Error>> {
    ///     Ok(factory.open(PreviewStage::Input, Dimensions::new(640, 360)?)?)
    /// }
    /// ```
    fn open(&self, stage: PreviewStage, dimensions: Dimensions)
    -> Result<PreviewOutput, SinkError>;
}

/// Whether an application reads the virtual camera. The sink records it, and
/// the daemon puts the camera on standby while nothing reads it.
#[derive(Debug, Clone, Default)]
pub struct CameraDemand {
    reading: Arc<AtomicBool>,
    changes: ChangeNotifier,
}

impl CameraDemand {
    /// Records whether an application reads the camera, and wakes the
    /// subscribers when that changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::CameraDemand;
    ///
    /// let demand = CameraDemand::default();
    /// demand.set_reading(true);
    /// assert!(demand.is_reading());
    /// ```
    pub fn set_reading(&self, reading: bool) {
        if self.reading.swap(reading, Ordering::Relaxed) != reading {
            self.changes.notify();
        }
    }

    /// Whether an application reads the camera.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::CameraDemand;
    ///
    /// assert!(!CameraDemand::default().is_reading());
    /// ```
    #[must_use]
    pub fn is_reading(&self) -> bool {
        self.reading.load(Ordering::Relaxed)
    }

    /// Returns a subscription to the moments when an application starts or
    /// stops reading the camera.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::CameraDemand;
    ///
    /// # futures_executor::block_on(async {
    /// let demand = CameraDemand::default();
    /// let mut changes = demand.subscribe();
    /// demand.set_reading(true);
    /// changes.changed().await;
    /// # });
    /// ```
    #[must_use]
    pub fn subscribe(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }
}

/// Counts the watchers of the output preview. An effect makes a preview
/// thumbnail of each output frame only while the count is above zero.
#[derive(Debug, Clone, Default)]
pub struct OutputPreviewDemand {
    watchers: Arc<AtomicUsize>,
    changes: ChangeNotifier,
}

impl OutputPreviewDemand {
    /// Returns whether anything watches the output preview.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::OutputPreviewDemand;
    ///
    /// assert!(!OutputPreviewDemand::default().is_watched());
    /// ```
    #[must_use]
    pub fn is_watched(&self) -> bool {
        self.watchers.load(Ordering::Relaxed) > 0
    }

    /// Starts watching the output preview. The watch lasts until the
    /// returned value is dropped.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::OutputPreviewDemand;
    ///
    /// let demand = OutputPreviewDemand::default();
    /// let watch = demand.watch();
    /// assert!(demand.is_watched());
    /// drop(watch);
    /// assert!(!demand.is_watched());
    /// ```
    #[must_use = "the watch ends when the value is dropped"]
    pub fn watch(&self) -> OutputPreviewWatch {
        if self.watchers.fetch_add(1, Ordering::Relaxed) == 0 {
            self.changes.notify();
        }
        OutputPreviewWatch {
            demand: self.clone(),
        }
    }

    /// Returns a subscription to the moments when the preview gets its
    /// first watcher or loses its last.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::OutputPreviewDemand;
    ///
    /// # futures_executor::block_on(async {
    /// let demand = OutputPreviewDemand::default();
    /// let mut changes = demand.subscribe();
    /// let _watch = demand.watch();
    /// changes.changed().await;
    /// # });
    /// ```
    #[must_use]
    pub fn subscribe(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }
}

/// One watcher of the output preview, from [`OutputPreviewDemand::watch`].
#[derive(Debug)]
pub struct OutputPreviewWatch {
    demand: OutputPreviewDemand,
}

impl Drop for OutputPreviewWatch {
    fn drop(&mut self) {
        if self.demand.watchers.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.demand.changes.notify();
        }
    }
}

/// Whether the pipeline has any leases for the input preview.
#[derive(Clone, Default)]
pub struct InputPreviewDemand {
    watched: Arc<AtomicBool>,
}

impl InputPreviewDemand {
    /// Returns whether an input preview lease is active.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::InputPreviewDemand;
    ///
    /// assert!(!InputPreviewDemand::default().is_watched());
    /// ```
    #[must_use]
    pub fn is_watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed)
    }

    pub(crate) fn set_watched(&self, watched: bool) {
        self.watched.store(watched, Ordering::Relaxed);
    }
}

/// The largest width of a preview image, in pixels, from
/// [`PreviewWidth::MIN`] to [`PreviewWidth::MAX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreviewWidth(NonZeroU32);

impl PreviewWidth {
    /// The narrowest preview.
    pub const MIN: Self = Self(NonZeroU32::new(16).expect("16 is not zero"));
    /// The widest preview.
    pub const MAX: Self = Self(NonZeroU32::new(1280).expect("1280 is not zero"));
    /// The width of a preview when the caller does not choose one.
    pub const DEFAULT: Self = Self(NonZeroU32::new(240).expect("240 is not zero"));
    /// The width of the thumbnails that GPU frames keep for previews. The
    /// settings app's previews are this wide, and the Shell extension's are
    /// narrower, so their previews read only the thumbnail.
    pub const THUMBNAIL: Self = Self(NonZeroU32::new(640).expect("640 is not zero"));

    /// Returns `width` limited to the range from [`PreviewWidth::MIN`] to
    /// [`PreviewWidth::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::PreviewWidth;
    ///
    /// assert_eq!(PreviewWidth::clamped(0), PreviewWidth::MIN);
    /// assert_eq!(PreviewWidth::clamped(320).get(), 320);
    /// assert_eq!(PreviewWidth::clamped(99_999), PreviewWidth::MAX);
    /// ```
    #[must_use]
    pub const fn clamped(width: u32) -> Self {
        if width < Self::MIN.get() {
            return Self::MIN;
        }
        if width > Self::MAX.get() {
            return Self::MAX;
        }
        match NonZeroU32::new(width) {
            Some(width) => Self(width),
            None => Self::MIN,
        }
    }

    /// Returns the width in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::PreviewWidth;
    ///
    /// assert_eq!(PreviewWidth::DEFAULT.get(), 240);
    /// ```
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// Returns the size of a preview of `source`.
    ///
    /// # Errors
    ///
    /// Returns a frame error if the preview dimensions are invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PreviewWidth};
    /// assert_eq!(
    ///     PreviewWidth::THUMBNAIL.dimensions(Dimensions::new(1280, 720)?)?,
    ///     Dimensions::new(640, 360)?,
    /// );
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    pub fn dimensions(self, source: Dimensions) -> Result<Dimensions, FrameError> {
        let width = self.get();
        if source.width() <= width {
            return Ok(source);
        }
        let height =
            (u64::from(source.height()) * u64::from(width)).div_ceil(u64::from(source.width()));
        Dimensions::new(
            width,
            u32::try_from(height).unwrap_or(source.height()).max(1),
        )
    }
}

impl Default for PreviewWidth {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for PreviewWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A preview width that is not a whole number of pixels from
/// [`PreviewWidth::MIN`] to [`PreviewWidth::MAX`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("'{0}' is not a width from {min} to {max} pixels", min = PreviewWidth::MIN, max = PreviewWidth::MAX)]
pub struct InvalidPreviewWidth(pub String);

/// Parses a width in pixels, rejecting one outside the range from
/// [`PreviewWidth::MIN`] to [`PreviewWidth::MAX`].
///
/// # Errors
///
/// Returns [`InvalidPreviewWidth`] if `raw` is not a whole number in that
/// range.
///
/// # Examples
///
/// ```
/// use dp2_core::PreviewWidth;
///
/// assert_eq!("320".parse::<PreviewWidth>()?.get(), 320);
/// assert!("8".parse::<PreviewWidth>().is_err());
/// # Ok::<(), dp2_core::InvalidPreviewWidth>(())
/// ```
impl FromStr for PreviewWidth {
    type Err = InvalidPreviewWidth;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        raw.parse::<u32>()
            .ok()
            .filter(|width| (Self::MIN.get()..=Self::MAX.get()).contains(width))
            .map(Self::clamped)
            .ok_or_else(|| InvalidPreviewWidth(raw.into()))
    }
}

/// Downsampled RGBA8 preview image suitable for inline UI display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewFrame {
    /// Preview frame dimensions in pixels.
    pub dimensions: Dimensions,
    /// Packed RGBA8 pixel data (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Source frame sequence number.
    pub sequence: u64,
}

/// Downsamples `frame` to a packed RGBA8 [`PreviewFrame`] whose width does not
/// exceed `max_width` while preserving aspect ratio.
///
/// # Errors
///
/// Returns a [`FrameError`] if the downsampled dimensions are invalid.
///
/// # Examples
///
/// ```
/// use dp2_core::{Dimensions, PixelFormat, PreviewWidth, VideoFrame, downsample_preview};
///
/// let frame = VideoFrame::packed(
///     Dimensions::new(32, 2)?,
///     PixelFormat::Rgb8,
///     0,
///     7,
///     vec![200; 32 * 2 * 3],
/// )?;
/// let preview = downsample_preview(&frame, PreviewWidth::MIN)?;
/// assert_eq!(preview.dimensions, Dimensions::new(16, 1)?);
/// assert_eq!(preview.rgba, [200, 200, 200, 255].repeat(16));
/// assert_eq!(preview.sequence, 7);
/// # Ok::<(), dp2_core::FrameError>(())
/// ```
pub fn downsample_preview(
    frame: &VideoFrame,
    max_width: PreviewWidth,
) -> Result<PreviewFrame, FrameError> {
    let dimensions = max_width.dimensions(frame.dimensions())?;
    let dst_w = dimensions.width();
    let dst_h = dimensions.height();
    let thumbnail = frame
        .device()
        .and_then(DeviceFrame::thumbnail)
        .filter(|thumbnail| thumbnail.dimensions().width() >= dst_w)
        .map(|thumbnail| VideoFrame::on_device(thumbnail, frame.timestamp_ns(), frame.sequence()));
    let source = thumbnail.as_ref().unwrap_or(frame);
    let data = source.data()?;
    let stride = source.stride();
    let bytes_per_pixel = source.format().bytes_per_pixel();
    let [red, green, blue] = match source.format() {
        PixelFormat::Rgba8 | PixelFormat::Rgb8 => [0, 1, 2],
        PixelFormat::Bgra8 | PixelFormat::Bgr8 => [2, 1, 0],
    };

    let src_width = source.dimensions().width() as usize;
    let src_height = source.dimensions().height() as usize;
    let dst_width = dst_w as usize;
    let dst_height = dst_h as usize;

    let mut rgba = Vec::with_capacity(dst_width * dst_height * 4);
    for y in 0..dst_height {
        let row = &data[((y * src_height) / dst_height) * stride..];
        for x in 0..dst_width {
            let pixel = &row[((x * src_width) / dst_width) * bytes_per_pixel..];
            rgba.extend_from_slice(&[pixel[red], pixel[green], pixel[blue], 255]);
        }
    }

    Ok(PreviewFrame {
        dimensions,
        rgba,
        sequence: frame.sequence(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::testing::FakeDeviceFrame;

    #[rstest]
    #[case::rgb(PixelFormat::Rgb8, vec![1, 2, 3, 4, 5, 6])]
    #[case::bgr(PixelFormat::Bgr8, vec![3, 2, 1, 6, 5, 4])]
    #[case::rgba(PixelFormat::Rgba8, vec![1, 2, 3, 9, 4, 5, 6, 9])]
    #[case::bgra(PixelFormat::Bgra8, vec![3, 2, 1, 9, 6, 5, 4, 9])]
    fn a_preview_has_opaque_rgba_pixels_whatever_the_frames_format(
        #[case] format: PixelFormat,
        #[case] pixels: Vec<u8>,
    ) -> Result<(), FrameError> {
        let frame = VideoFrame::packed(Dimensions::new(2, 1)?, format, 0, 5, pixels)?;

        let preview = downsample_preview(&frame, PreviewWidth::MIN)?;

        assert_eq!(
            preview,
            PreviewFrame {
                dimensions: Dimensions::new(2, 1)?,
                rgba: vec![1, 2, 3, 255, 4, 5, 6, 255],
                sequence: 5,
            }
        );
        Ok(())
    }

    #[rstest]
    #[case::as_wide_as_the_thumbnail(32, (32, 2), 9, 0)]
    #[case::narrower_than_the_thumbnail(16, (16, 1), 9, 0)]
    #[case::wider_than_the_thumbnail(64, (64, 4), 1, 1)]
    fn previews_read_a_thumbnail_that_is_wide_enough(
        #[case] width: u32,
        #[case] size: (u32, u32),
        #[case] grey: u8,
        #[case] full_downloads: usize,
    ) -> Result<(), FrameError> {
        let thumbnail = FakeDeviceFrame::new(
            Dimensions::new(32, 2)?,
            PixelFormat::Rgb8,
            vec![9; 32 * 2 * 3],
        );
        let full = Arc::new(
            FakeDeviceFrame::new(
                Dimensions::new(64, 4)?,
                PixelFormat::Rgb8,
                vec![1; 64 * 4 * 3],
            )
            .with_thumbnail(thumbnail),
        );
        let frame = VideoFrame::on_device(full.clone(), 0, 5);

        let preview = downsample_preview(&frame, PreviewWidth::clamped(width))?;

        assert_eq!(
            (preview, full.downloads()),
            (
                PreviewFrame {
                    dimensions: Dimensions::new(size.0, size.1)?,
                    rgba: [grey, grey, grey, 255].repeat((size.0 * size.1) as usize),
                    sequence: 5,
                },
                full_downloads
            )
        );
        Ok(())
    }

    #[test]
    fn downsample_preview_preserves_aspect_ratio() -> Result<(), FrameError> {
        let frame = VideoFrame::packed(
            Dimensions::new(640, 480)?,
            PixelFormat::Rgba8,
            0,
            3,
            vec![42; 640 * 480 * 4],
        )?;
        let preview = downsample_preview(&frame, PreviewWidth::DEFAULT)?;
        assert_eq!(preview.dimensions, Dimensions::new(240, 180)?);
        assert_eq!(preview.rgba.len(), 240 * 180 * 4);
        assert_eq!(preview.sequence, 3);
        Ok(())
    }
}
