// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Deterministic test doubles for `dp2-core` traits.

use std::{
    any::Any,
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use crate::{
    ActiveModel, CaptureFormat, ChangeNotifier, ChangeSubscription, Clock, DepthError,
    DepthEstimator, DepthMap, DeviceDepth, DeviceFrame, Dimensions, DownloadPolicy, ErrorCause,
    EstimatorSink, ExecutionProvider, FrameRate, JobBoard, JobEnd, JobHandle, JobId, JobKind,
    JobProgress, JobTarget, ModelControl, ModelControlError, ModelDescriptor, ModelId, ModelJob,
    ModelRefreshReport, ModelRefreshStatus, ModelState, ModelTier, ModelsSnapshot, PipelineStatus,
    PixelFormat, SettingsStore, SinkError, SinkInfo, SourceError, SourceFactory, SourceInfo,
    SourceKind, SourceName, SourceStop, SourceTarget, StateObserver, UserSettings,
    VideoDeviceDescriptor, VideoFrame, VideoSink, VideoSource,
};

/// [`SettingsStore`] that records each save, or fails every save.
#[derive(Debug, Default)]
pub struct FakeSettingsStore {
    saved: Mutex<Vec<UserSettings>>,
    failure: Option<ErrorCause>,
}

impl FakeSettingsStore {
    /// Creates a store whose saves succeed.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SettingsStore, UserSettings, testing::FakeSettingsStore};
    ///
    /// let store = FakeSettingsStore::new();
    /// store.save(&UserSettings::default())?;
    /// assert_eq!(store.saved(), vec![UserSettings::default()]);
    /// # Ok::<(), dp2_core::ErrorCause>(())
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a store whose saves fail with an I/O error that reports a
    /// full disk.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SettingsStore, UserSettings, testing::FakeSettingsStore};
    ///
    /// let store = FakeSettingsStore::failing();
    /// assert_eq!(store.save(&UserSettings::default()).err(), store.failure());
    /// assert_eq!(store.saved(), Vec::new());
    /// ```
    #[must_use]
    pub fn failing() -> Self {
        Self {
            saved: Mutex::default(),
            failure: Some(ErrorCause::new(std::io::Error::new(
                std::io::ErrorKind::StorageFull,
                "disk full",
            ))),
        }
    }

    /// Returns the error that every save fails with, if the store fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::FakeSettingsStore;
    ///
    /// assert_eq!(FakeSettingsStore::new().failure(), None);
    /// ```
    #[must_use]
    pub fn failure(&self) -> Option<ErrorCause> {
        self.failure.clone()
    }

    /// Returns the settings saved so far, oldest first.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::FakeSettingsStore;
    ///
    /// assert_eq!(FakeSettingsStore::new().saved(), Vec::new());
    /// ```
    #[must_use]
    pub fn saved(&self) -> Vec<UserSettings> {
        lock(&self.saved).clone()
    }
}

impl SettingsStore for FakeSettingsStore {
    fn save(&self, settings: &UserSettings) -> Result<(), ErrorCause> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        lock(&self.saved).push(*settings);
        Ok(())
    }
}

/// In-memory [`VideoSource`] that yields pre-scripted frames or errors.
#[derive(Debug)]
pub struct FakeVideoSource {
    info: SourceInfo,
    items: VecDeque<Result<VideoFrame, SourceError>>,
    frame_rate: Option<FrameRate>,
    capture_format: Option<CaptureFormat>,
}

impl FakeVideoSource {
    /// Creates an empty source that immediately signals end-of-stream.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{VideoSource, testing::FakeVideoSource};
    ///
    /// let mut source = FakeVideoSource::empty("cam0", "Test Camera");
    /// assert_eq!(source.next_frame()?, None);
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    #[must_use]
    pub fn empty(name: impl AsRef<str>, description: impl Into<String>) -> Self {
        Self {
            info: SourceInfo {
                name: SourceName::new(name.as_ref()).expect("a fake source has a name"),
                description: description.into(),
            },
            items: VecDeque::new(),
            frame_rate: None,
            capture_format: None,
        }
    }

    /// Creates a source that yields `frames` in order and then returns
    /// `Ok(None)`.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame, VideoSource, testing::FakeVideoSource};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 1, vec![0; 3])?;
    /// let mut source = FakeVideoSource::from_frames("cam0", "Camera", vec![frame.clone()]);
    /// assert_eq!(source.next_frame()?, Some(frame));
    /// assert_eq!(source.next_frame()?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn from_frames(
        name: impl AsRef<str>,
        description: impl Into<String>,
        frames: Vec<VideoFrame>,
    ) -> Self {
        Self {
            info: SourceInfo {
                name: SourceName::new(name.as_ref()).expect("a fake source has a name"),
                description: description.into(),
            },
            items: frames.into_iter().map(Ok).collect(),
            frame_rate: None,
            capture_format: None,
        }
    }

    /// Makes the source report `rate` as its frame rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{FrameRate, VideoSource, testing::FakeVideoSource};
    ///
    /// let rate = FrameRate::new(30, 1);
    /// let source = FakeVideoSource::empty("cam0", "Camera").with_frame_rate(rate);
    /// assert_eq!(source.frame_rate(), rate);
    /// ```
    #[must_use]
    pub const fn with_frame_rate(mut self, rate: Option<FrameRate>) -> Self {
        self.frame_rate = rate;
        self
    }

    /// Makes the source report `format` as its capture format.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CaptureFormat, VideoSource, testing::FakeVideoSource};
    ///
    /// let source = FakeVideoSource::empty("cam0", "Camera").with_capture_format(CaptureFormat::Mjpeg);
    /// assert_eq!(source.capture_format(), Some(CaptureFormat::Mjpeg));
    /// ```
    #[must_use]
    pub const fn with_capture_format(mut self, format: CaptureFormat) -> Self {
        self.capture_format = Some(format);
        self
    }

    /// Appends an error to the source queue.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceError, VideoSource, testing::FakeVideoSource};
    ///
    /// let mut source = FakeVideoSource::empty("cam0", "Camera");
    /// source.push_error(SourceError::Disconnected);
    /// assert_eq!(source.next_frame(), Err(SourceError::Disconnected));
    /// ```
    pub fn push_error(&mut self, error: SourceError) {
        self.items.push_back(Err(error));
    }
}

impl VideoSource for FakeVideoSource {
    fn info(&self) -> Option<SourceInfo> {
        Some(self.info.clone())
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        match self.items.pop_front() {
            Some(Ok(frame)) => Ok(Some(frame)),
            Some(Err(err)) => Err(err),
            None => Ok(None),
        }
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.frame_rate
    }

    fn capture_format(&self) -> Option<CaptureFormat> {
        self.capture_format
    }
}

/// In-memory [`VideoSink`] that records every published frame.
#[derive(Debug)]
pub struct SpyVideoSink {
    info: SinkInfo,
    frames: Vec<VideoFrame>,
    fail_with: Option<SinkError>,
}

impl SpyVideoSink {
    /// Creates an empty recording sink.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::SpyVideoSink;
    ///
    /// let sink = SpyVideoSink::new("dp2", "Depth Camera");
    /// assert!(sink.frames().is_empty());
    /// ```
    #[must_use]
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            info: SinkInfo {
                name: name.into(),
                description: description.into(),
            },
            frames: Vec::new(),
            fail_with: None,
        }
    }

    /// Configures the sink to fail on subsequent publish calls.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     Dimensions, PixelFormat, SinkError, VideoFrame, VideoSink, testing::SpyVideoSink,
    /// };
    ///
    /// let mut sink = SpyVideoSink::new("dp2", "Depth Camera");
    /// sink.set_error(SinkError::Disconnected);
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 1, vec![0; 3])?;
    /// assert_eq!(sink.publish_frame(&frame), Err(SinkError::Disconnected));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_error(&mut self, error: SinkError) {
        self.fail_with = Some(error);
    }

    /// Returns all frames published to this sink in arrival order.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame, VideoSink, testing::SpyVideoSink};
    ///
    /// let mut sink = SpyVideoSink::new("dp2", "Depth Camera");
    /// let frame = VideoFrame::packed(
    ///     Dimensions::new(1, 1)?,
    ///     PixelFormat::Rgb8,
    ///     0,
    ///     1,
    ///     vec![1, 2, 3],
    /// )?;
    /// sink.publish_frame(&frame)?;
    /// assert_eq!(sink.frames(), &[frame]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn frames(&self) -> &[VideoFrame] {
        &self.frames
    }
}

impl VideoSink for SpyVideoSink {
    fn info(&self) -> SinkInfo {
        self.info.clone()
    }

    fn publish_frame(&mut self, frame: &VideoFrame) -> Result<(), SinkError> {
        if let Some(ref err) = self.fail_with {
            return Err(err.clone());
        }
        self.frames.push(frame.clone());
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum DepthPattern {
    Constant(f32),
    HorizontalGradient { left_meters: f32, right_meters: f32 },
    Error(DepthError),
}

/// Deterministic [`DepthEstimator`] fake that records `estimate` and `reset`
/// counts.
#[derive(Debug, Clone)]
pub struct FakeDepthEstimator {
    pattern: DepthPattern,
    focal_length_px: f32,
    estimate_calls: usize,
    reset_calls: usize,
}

impl FakeDepthEstimator {
    /// Creates an estimator that returns a uniform metric depth for every
    /// pixel.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DepthEstimator, Dimensions, PixelFormat, VideoFrame, testing::FakeDepthEstimator,
    /// };
    ///
    /// let mut est = FakeDepthEstimator::constant(2.5, 500.0);
    /// let frame = VideoFrame::packed(Dimensions::new(2, 1)?, PixelFormat::Rgb8, 0, 0, vec![0; 6])?;
    /// let depth = est.estimate(&frame)?;
    /// assert_eq!(depth.values_meters(), &[2.5, 2.5]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn constant(depth_meters: f32, focal_length_px: f32) -> Self {
        Self {
            pattern: DepthPattern::Constant(depth_meters),
            focal_length_px,
            estimate_calls: 0,
            reset_calls: 0,
        }
    }

    /// Creates an estimator that linearly interpolates depth from `left_meters`
    /// to `right_meters` across each row.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DepthEstimator, Dimensions, PixelFormat, VideoFrame, testing::FakeDepthEstimator,
    /// };
    ///
    /// let mut est = FakeDepthEstimator::horizontal_gradient(1.0, 3.0, 500.0);
    /// let frame = VideoFrame::packed(Dimensions::new(3, 1)?, PixelFormat::Rgb8, 0, 0, vec![0; 9])?;
    /// let depth = est.estimate(&frame)?;
    /// assert_eq!(depth.values_meters(), &[1.0, 2.0, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn horizontal_gradient(
        left_meters: f32,
        right_meters: f32,
        focal_length_px: f32,
    ) -> Self {
        Self {
            pattern: DepthPattern::HorizontalGradient {
                left_meters,
                right_meters,
            },
            focal_length_px,
            estimate_calls: 0,
            reset_calls: 0,
        }
    }

    /// Creates an estimator that always fails with `error`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DepthError, DepthEstimator, Dimensions, ErrorCause, PixelFormat, VideoFrame,
    ///     testing::FakeDepthEstimator,
    /// };
    ///
    /// let boom = DepthError::Inference(ErrorCause::new(std::io::Error::other("boom")));
    /// let mut est = FakeDepthEstimator::failing(boom.clone());
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 0, vec![0; 3])?;
    /// assert_eq!(est.estimate(&frame), Err(boom));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn failing(error: DepthError) -> Self {
        Self {
            pattern: DepthPattern::Error(error),
            focal_length_px: 500.0,
            estimate_calls: 0,
            reset_calls: 0,
        }
    }

    /// Returns the number of times [`DepthEstimator::estimate`] was called.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::FakeDepthEstimator;
    ///
    /// let est = FakeDepthEstimator::constant(1.0, 500.0);
    /// assert_eq!(est.estimate_calls(), 0);
    /// ```
    #[must_use]
    pub const fn estimate_calls(&self) -> usize {
        self.estimate_calls
    }

    /// Returns the number of times [`DepthEstimator::reset`] was called.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthEstimator, testing::FakeDepthEstimator};
    ///
    /// let mut est = FakeDepthEstimator::constant(1.0, 500.0);
    /// est.reset();
    /// assert_eq!(est.reset_calls(), 1);
    /// ```
    #[must_use]
    pub const fn reset_calls(&self) -> usize {
        self.reset_calls
    }
}

impl DepthEstimator for FakeDepthEstimator {
    fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
        self.estimate_calls += 1;
        let dims = frame.dimensions();
        let values = match &self.pattern {
            DepthPattern::Constant(d) => vec![*d; dims.pixel_count()],
            DepthPattern::HorizontalGradient {
                left_meters,
                right_meters,
            } => {
                let w = dims.width() as usize;
                let h = dims.height() as usize;
                let mut out = Vec::with_capacity(w * h);
                for _y in 0..h {
                    for x in 0..w {
                        let t = if w <= 1 {
                            0.0
                        } else {
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "test frame dimensions are small"
                            )]
                            let frac = (x as f32) / ((w - 1) as f32);
                            frac
                        };
                        out.push(left_meters + (right_meters - left_meters) * t);
                    }
                }
                out
            }
            DepthPattern::Error(err) => return Err(err.clone()),
        };

        DepthMap::new(dims, values, self.focal_length_px)
    }

    fn reset(&mut self) {
        self.reset_calls += 1;
    }
}

/// Deterministic [`Clock`] that advances by a fixed duration on each call to
/// [`Clock::now`].
///
/// Clones share the same time, so a test can keep a clone and call
/// [`FakeClock::advance`] after handing the clock to a pipeline.
#[derive(Debug, Clone)]
pub struct FakeClock {
    step_nanos: u64,
    current_nanos: Arc<AtomicU64>,
}

impl FakeClock {
    /// Creates a clock that starts at zero and advances by `step` on each read.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_core::{Clock, testing::FakeClock};
    ///
    /// let clock = FakeClock::with_step(Duration::from_millis(10));
    /// assert_eq!(clock.now(), Duration::from_millis(0));
    /// assert_eq!(clock.now(), Duration::from_millis(10));
    /// ```
    #[must_use]
    pub fn with_step(step: Duration) -> Self {
        let step_nanos = u64::try_from(step.as_nanos()).unwrap_or(u64::MAX);
        Self {
            step_nanos,
            current_nanos: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Moves the clock forward by `by` without counting as a read.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_core::{Clock, testing::FakeClock};
    ///
    /// let clock = FakeClock::with_step(Duration::from_millis(10));
    /// clock.clone().advance(Duration::from_secs(5));
    /// assert_eq!(clock.now(), Duration::from_secs(5));
    /// ```
    pub fn advance(&self, by: Duration) {
        let nanos = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
        self.current_nanos.fetch_add(nanos, Ordering::AcqRel);
    }
}

impl Clock for FakeClock {
    fn now(&self) -> Duration {
        let nanos = self
            .current_nanos
            .fetch_add(self.step_nanos, Ordering::AcqRel);
        Duration::from_nanos(nanos)
    }
}

/// Thread-safe [`StateObserver`] spy that records every status notification.
#[derive(Debug, Default)]
pub struct SpyObserver {
    snapshots: Mutex<Vec<PipelineStatus>>,
    changed: Condvar,
}

impl SpyObserver {
    /// Creates an empty status observer spy.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::SpyObserver;
    ///
    /// let observer = SpyObserver::new();
    /// assert!(observer.snapshots().is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a copy of all status snapshots observed so far.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::SpyObserver;
    ///
    /// let observer = SpyObserver::new();
    /// assert_eq!(observer.snapshots().len(), 0);
    /// ```
    #[must_use]
    pub fn snapshots(&self) -> Vec<PipelineStatus> {
        self.snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Blocks until a recorded snapshot satisfies `predicate` and returns it.
    /// Snapshots recorded before the call also count.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, StateObserver,
    ///     testing::SpyObserver,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "dp2".into(),
    ///         description: "Depth".into(),
    ///     },
    /// )?;
    /// let observer = SpyObserver::new();
    /// observer.on_status_changed(&controller.status());
    /// assert_eq!(
    ///     observer.wait_for(|status| status.frames_processed == 0),
    ///     controller.status()
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn wait_for(&self, predicate: impl Fn(&PipelineStatus) -> bool) -> PipelineStatus {
        let mut snapshots = self
            .snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(status) = snapshots.iter().find(|status| predicate(status)) {
                return status.clone();
            }
            snapshots = self
                .changed
                .wait(snapshots)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl StateObserver for SpyObserver {
    fn on_status_changed(&self, status: &PipelineStatus) {
        self.snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(status.clone());
        self.changed.notify_all();
    }
}

struct RegisteredSource {
    descriptor: VideoDeviceDescriptor,
    frames: Vec<VideoFrame>,
}

/// Deterministic in-memory [`SourceFactory`] for testing runtime source
/// switching and video import without PipeWire.
#[derive(Default)]
pub struct FakeSourceFactory {
    sources: Mutex<BTreeMap<SourceName, RegisteredSource>>,
    changes: ChangeNotifier,
    open: Arc<OpenSources>,
    on_next_open: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// The number of a [`FakeSourceFactory`]'s sources that are open, which a
/// test can wait on.
#[derive(Debug, Default)]
struct OpenSources {
    count: Mutex<usize>,
    changed: Condvar,
}

impl OpenSources {
    fn change(&self, update: impl FnOnce(&mut usize)) {
        update(
            &mut self
                .count
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        self.changed.notify_all();
    }

    fn get(&self) -> usize {
        *self
            .count
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// A [`FakeVideoSource`] that counts itself as open until it is dropped.
struct CountedSource {
    inner: FakeVideoSource,
    open: Arc<OpenSources>,
}

impl VideoSource for CountedSource {
    fn info(&self) -> Option<SourceInfo> {
        self.inner.info()
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        self.inner.next_frame()
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.inner.frame_rate()
    }

    fn capture_format(&self) -> Option<CaptureFormat> {
        self.inner.capture_format()
    }
}

impl Drop for CountedSource {
    fn drop(&mut self) {
        self.open.change(|count| *count = count.saturating_sub(1));
    }
}

impl FakeSourceFactory {
    /// Creates an empty fake source factory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceFactory, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// assert!(factory.list_sources()?.is_empty());
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a fake camera source yielding `frames`.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceFactory, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// factory.register_frames("cam0", "Test Camera", vec![]);
    /// assert_eq!(factory.list_sources()?.len(), 1);
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    pub fn register_frames(
        &self,
        name: impl AsRef<str>,
        description: impl Into<String>,
        frames: Vec<VideoFrame>,
    ) {
        let name = SourceName::new(name.as_ref()).expect("a fake source has a name");
        let descriptor = VideoDeviceDescriptor {
            name: name.clone(),
            description: description.into(),
            kind: SourceKind::Camera,
        };
        self.sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name, RegisteredSource { descriptor, frames });
        self.changes.notify();
    }

    /// Registers a fake camera source that immediately reaches end-of-stream.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceFactory, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// factory.register_empty("cam1", "Empty Camera");
    /// assert_eq!(factory.list_sources()?.len(), 1);
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    pub fn register_empty(&self, name: impl AsRef<str>, description: impl Into<String>) {
        self.register_frames(name, description, Vec::new());
    }

    /// Removes the source called `name`, as when a camera is unplugged.
    /// Sources that are already open keep their frames.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceFactory, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// factory.register_empty("cam0", "Camera");
    /// factory.unregister("cam0");
    /// assert!(factory.list_sources()?.is_empty());
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    pub fn unregister(&self, name: impl AsRef<str>) {
        self.sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(name.as_ref());
        self.changes.notify();
    }

    /// Returns how many opened sources have not been dropped yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceFactory, SourceStop, SourceTarget, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// factory.register_empty("cam0", "Camera");
    /// let source = factory.open_source(
    ///     &SourceTarget::named("cam0").expect("a test source has a name"),
    ///     SourceStop::new(),
    /// )?;
    /// assert_eq!(factory.open_sources(), 1);
    /// drop(source);
    /// assert_eq!(factory.open_sources(), 0);
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    #[must_use]
    pub fn open_sources(&self) -> usize {
        self.open.get()
    }

    /// Blocks until exactly `count` of the factory's sources are open.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceFactory, SourceStop, SourceTarget, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// factory.register_empty("cam0", "Camera");
    /// let source = factory.open_source(
    ///     &SourceTarget::named("cam0").expect("a test source has a name"),
    ///     SourceStop::new(),
    /// )?;
    /// drop(source);
    /// factory.wait_for_open_sources(0);
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    pub fn wait_for_open_sources(&self, count: usize) {
        let open = self
            .open
            .count
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _open = self
            .open
            .changed
            .wait_while(open, |open| *open != count)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }

    /// Runs `hook` during the next [`SourceFactory::open_source`], after the
    /// source has opened and before the call returns. A test uses it to
    /// change the pipeline while a source is opening.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::{
    ///     Arc,
    ///     atomic::{AtomicBool, Ordering},
    /// };
    ///
    /// use dp2_core::{SourceFactory, SourceStop, SourceTarget, testing::FakeSourceFactory};
    ///
    /// let factory = FakeSourceFactory::new();
    /// factory.register_empty("cam0", "Camera");
    /// let ran = Arc::new(AtomicBool::new(false));
    /// let flag = Arc::clone(&ran);
    /// factory.on_next_open(move || flag.store(true, Ordering::Release));
    /// let _source = factory.open_source(
    ///     &SourceTarget::named("cam0").expect("a test source has a name"),
    ///     SourceStop::new(),
    /// )?;
    /// assert!(ran.load(Ordering::Acquire));
    /// # Ok::<(), dp2_core::SourceError>(())
    /// ```
    pub fn on_next_open(&self, hook: impl FnOnce() + Send + 'static) {
        *self
            .on_next_open
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Box::new(hook));
    }
}

impl SourceFactory for FakeSourceFactory {
    fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError> {
        Ok(self
            .sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|entry| entry.descriptor.clone())
            .collect())
    }

    fn subscribe(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }

    fn open_source(
        &self,
        target: &SourceTarget,
        _stop: SourceStop,
    ) -> Result<Box<dyn VideoSource>, SourceError> {
        let guard = self
            .sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = match target {
            SourceTarget::Named(name) => guard
                .get(name)
                .ok_or_else(|| SourceError::UnknownSource(name.clone()))?,
            SourceTarget::Default => guard.values().next().ok_or(SourceError::NoDefaultSource)?,
        };
        self.open.change(|count| *count += 1);
        let source = Box::new(CountedSource {
            inner: FakeVideoSource::from_frames(
                entry.descriptor.name.clone(),
                entry.descriptor.description.clone(),
                entry.frames.clone(),
            ),
            open: Arc::clone(&self.open),
        });
        drop(guard);
        let hook = self
            .on_next_open
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(hook) = hook {
            hook();
        }
        Ok(source)
    }

    fn import_video(&self, path: &Path) -> Result<VideoDeviceDescriptor, SourceError> {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
        let name = SourceName::new(format!("dp2-video-{stem}")).expect("the name has a prefix");
        let descriptor = VideoDeviceDescriptor {
            name: name.clone(),
            description: format!("Video: {stem}"),
            kind: SourceKind::ImportedVideo {
                path: path.to_path_buf(),
            },
        };
        self.sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                name,
                RegisteredSource {
                    descriptor: descriptor.clone(),
                    frames: Vec::new(),
                },
            );
        self.changes.notify();
        Ok(descriptor)
    }

    fn remove_video(&self, name: &SourceName) -> Result<(), SourceError> {
        let mut guard = self
            .sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match guard.get(name) {
            Some(entry) if matches!(entry.descriptor.kind, SourceKind::ImportedVideo { .. }) => {
                guard.remove(name);
                drop(guard);
                self.changes.notify();
                Ok(())
            }
            _ => Err(SourceError::UnknownSource(name.clone())),
        }
    }
}

struct RegisteredModel {
    descriptor: ModelDescriptor,
    depth_meters: f32,
}

/// Deterministic in-memory [`ModelControl`] for testing model selection and
/// model jobs without ONNX weights or a network.
///
/// By default every job finishes as soon as it is queued: a selection job
/// installs a [`FakeDepthEstimator`] through the [`EstimatorSink`] and a
/// refresh job reports every model as up to date. After
/// [`FakeModelControl::set_manual`], jobs stay unfinished until the test calls
/// [`FakeModelControl::report_progress`] and
/// [`FakeModelControl::complete_job`].
#[derive(Default)]
pub struct FakeModelControl {
    models: Mutex<BTreeMap<ModelId, RegisteredModel>>,
    board: Mutex<JobBoard>,
    sink: RwLock<Option<Arc<dyn EstimatorSink>>>,
    installed: Mutex<Option<ModelId>>,
    /// The model that loads when [`ModelControl::load_selected`] asks.
    selected: Mutex<Option<ModelId>>,
    manual: AtomicBool,
    downloads: Mutex<DownloadPolicy>,
    changes: ChangeNotifier,
}

impl FakeModelControl {
    /// Creates a fake with no models.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ModelControl, testing::FakeModelControl};
    ///
    /// let control = FakeModelControl::new();
    /// assert!(control.snapshot().models.is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a local fake model whose estimator returns a constant metric
    /// depth.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ModelControl, testing::FakeModelControl};
    ///
    /// let control = FakeModelControl::new();
    /// control.register_constant("s", "Depth Pro 2 S", "24M", 2.0);
    /// assert_eq!(control.snapshot().models.len(), 1);
    /// ```
    pub fn register_constant(
        &self,
        id: impl Into<String>,
        name: impl Into<String>,
        size_label: impl Into<String>,
        depth_meters: f32,
    ) {
        let model_id = ModelId::new(id);
        let descriptor = ModelDescriptor {
            id: model_id.clone(),
            name: name.into(),
            description: "Deterministic fake depth model".into(),
            size_label: size_label.into(),
            tier: ModelTier::Custom,
            streaming: false,
            state: ModelState::Local,
            job_id: None,
            last_job: None,
            removable: false,
        };
        lock(&self.models).insert(
            model_id,
            RegisteredModel {
                descriptor,
                depth_meters,
            },
        );
    }

    /// Sets the sink that receives estimators from finished selection jobs.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// FakeModelControl::new().set_sink(Arc::new(controller));
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_sink(&self, sink: Arc<dyn EstimatorSink>) {
        *self
            .sink
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sink);
    }

    /// Chooses whether jobs wait for [`FakeModelControl::complete_job`]
    /// (`true`) or finish as soon as they are queued (`false`, the default).
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobPhase, ModelControl, testing::FakeModelControl};
    ///
    /// let control = FakeModelControl::new();
    /// control.set_manual(true);
    /// let queued = control.refresh_models()?;
    /// assert_eq!(queued.job.phase, JobPhase::Waiting);
    /// # Ok::<(), dp2_core::ModelControlError>(())
    /// ```
    pub fn set_manual(&self, manual: bool) {
        self.manual.store(manual, Ordering::Release);
    }

    /// Marks job `id` as running with the given download progress.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobProgress, ModelControl, testing::FakeModelControl};
    ///
    /// let control = FakeModelControl::new();
    /// control.set_manual(true);
    /// let queued = control.refresh_models()?;
    /// control.report_progress(queued.job.id, 5, Some(10));
    /// assert_eq!(
    ///     control.snapshot().jobs[0].phase.progress(),
    ///     Some(JobProgress {
    ///         received_bytes: 5,
    ///         total_bytes: Some(10)
    ///     })
    /// );
    /// # Ok::<(), dp2_core::ModelControlError>(())
    /// ```
    pub fn report_progress(&self, id: JobId, received_bytes: u64, total_bytes: Option<u64>) {
        let mut board = lock(&self.board);
        board.start(id);
        board.set_progress(
            id,
            Some(JobProgress {
                received_bytes,
                total_bytes,
            }),
        );
        drop(board);
        self.changes.notify();
    }

    /// Finishes job `id` successfully, installing the selected model's
    /// estimator, and returns the finished job.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobEnd, JobPhase, ModelControl, testing::FakeModelControl};
    ///
    /// let control = FakeModelControl::new();
    /// control.set_manual(true);
    /// let queued = control.refresh_models()?;
    /// let finished = control.complete_job(queued.job.id).map(|j| j.phase);
    /// assert_eq!(finished, Some(JobPhase::Finished(JobEnd::Done)));
    /// # Ok::<(), dp2_core::ModelControlError>(())
    /// ```
    pub fn complete_job(&self, id: JobId) -> Option<ModelJob> {
        let job = lock(&self.board).get(id)?;
        match &job.target {
            JobTarget::SelectModel(model) => self.install(model),
            JobTarget::DownloadModel(model) => {
                if let Some(entry) = lock(&self.models).get_mut(model) {
                    entry.descriptor.state = ModelState::Local;
                }
                if lock(&self.installed).is_none() {
                    self.install(model);
                }
            }
            JobTarget::RestartModel(_) | JobTarget::MakeVariant(_) => {}
            JobTarget::RefreshModels => {
                let checked: Vec<ModelId> = lock(&self.models).keys().cloned().collect();
                let mut board = lock(&self.board);
                board.start(id);
                for model in checked {
                    board.add_refresh_result(
                        id,
                        ModelRefreshReport {
                            id: model,
                            status: ModelRefreshStatus::UpToDate,
                            message: None,
                        },
                    );
                }
            }
        }
        let finished = lock(&self.board).finish(id, JobEnd::Done);
        self.changes.notify();
        finished
    }

    /// Finishes job `id` as failed with `message` and returns the finished
    /// job.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobResult, ModelControl, testing::FakeModelControl};
    ///
    /// let control = FakeModelControl::new();
    /// control.set_manual(true);
    /// let queued = control.refresh_models()?;
    /// let failed = control.fail_job(queued.job.id, "offline");
    /// assert_eq!(
    ///     failed.and_then(|j| j.phase.end().map(|end| end.result())),
    ///     Some(JobResult::Failed)
    /// );
    /// # Ok::<(), dp2_core::ModelControlError>(())
    /// ```
    pub fn fail_job(&self, id: JobId, message: &str) -> Option<ModelJob> {
        let failed = lock(&self.board).finish(
            id,
            JobEnd::Failed {
                message: message.into(),
            },
        );
        self.changes.notify();
        failed
    }

    fn install(&self, model: &ModelId) {
        let Some(depth_meters) = lock(&self.models).get(model).map(|m| m.depth_meters) else {
            return;
        };
        let sink = self
            .sink
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(sink) = sink {
            sink.install_estimator(
                ActiveModel {
                    id: model.clone(),
                    execution_provider: Some(ExecutionProvider::Cpu),
                },
                Box::new(FakeDepthEstimator::constant(depth_meters, 500.0)),
            );
        }
        *lock(&self.installed) = Some(model.clone());
    }

    fn queue(&self, target: JobTarget) -> JobHandle {
        let queued = lock(&self.board).create(target, ());
        self.changes.notify();
        if self.manual.load(Ordering::Acquire) {
            return queued;
        }
        match self.complete_job(queued.job.id) {
            Some(job) => JobHandle {
                job,
                updates: queued.updates,
            },
            None => queued,
        }
    }
}

impl ModelControl for FakeModelControl {
    fn snapshot(&self) -> ModelsSnapshot {
        let board = lock(&self.board);
        let models = lock(&self.models)
            .values()
            .map(|entry| ModelDescriptor {
                job_id: board.active_job_for(&entry.descriptor.id),
                ..entry.descriptor.clone()
            })
            .collect();
        ModelsSnapshot {
            models,
            jobs: board.jobs(),
            downloads: *lock(&self.downloads),
        }
    }

    fn select_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        if !lock(&self.models).contains_key(id) {
            return Err(ModelControlError::UnknownModel(id.clone()));
        }
        let mut board = lock(&self.board);
        if let Some(existing) = board.active_job_for(id).and_then(|job| board.watch(job)) {
            return Ok(existing);
        }
        for job in board.active_of_kind(JobKind::SelectModel) {
            board.finish(
                job,
                JobEnd::Canceled {
                    reason: "replaced by a newer selection".into(),
                },
            );
        }
        if lock(&self.installed).as_ref() == Some(id) {
            return Ok(board.create_done(JobTarget::SelectModel(id.clone())));
        }
        drop(board);
        Ok(self.queue(JobTarget::SelectModel(id.clone())))
    }

    fn select_model_on_demand(&self, id: &ModelId) -> Result<Option<JobHandle>, ModelControlError> {
        let local = match lock(&self.models).get(id) {
            Some(entry) => entry.descriptor.state == ModelState::Local,
            None => return Err(ModelControlError::UnknownModel(id.clone())),
        };
        if !local {
            return self.select_model(id).map(Some);
        }
        *lock(&self.selected) = Some(id.clone());
        Ok(None)
    }

    fn load_selected(&self, _frames: Dimensions) {
        let Some(selected) = lock(&self.selected).clone() else {
            return;
        };
        let loading = !lock(&self.board)
            .active_of_kind(JobKind::SelectModel)
            .is_empty();
        if lock(&self.installed).is_some() || loading {
            return;
        }
        self.queue(JobTarget::SelectModel(selected));
    }

    fn download_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        let local = match lock(&self.models).get(id) {
            Some(entry) => entry.descriptor.state == ModelState::Local,
            None => return Err(ModelControlError::UnknownModel(id.clone())),
        };
        let board = lock(&self.board);
        if let Some(existing) = board.active_job_for(id).and_then(|job| board.watch(job)) {
            return Ok(existing);
        }
        drop(board);
        if local {
            return Ok(lock(&self.board).create_done(JobTarget::DownloadModel(id.clone())));
        }
        if !lock(&self.downloads).allows_downloads() {
            return Err(ModelControlError::DownloadDisabled(id.clone()));
        }
        Ok(self.queue(JobTarget::DownloadModel(id.clone())))
    }

    fn remove_model(&self, id: &ModelId) -> Result<(), ModelControlError> {
        if lock(&self.models).contains_key(id) {
            Err(ModelControlError::NotRemovable(id.clone()))
        } else {
            Err(ModelControlError::UnknownModel(id.clone()))
        }
    }

    fn subscribe(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }

    fn watch_job(&self, id: JobId) -> Result<JobHandle, ModelControlError> {
        lock(&self.board)
            .watch(id)
            .ok_or(ModelControlError::NoSuchJob(id))
    }

    fn refresh_models(&self) -> Result<JobHandle, ModelControlError> {
        Ok(self.queue(JobTarget::RefreshModels))
    }

    fn cancel_job(&self, id: JobId) -> Result<(), ModelControlError> {
        let finished = lock(&self.board).finish(
            id,
            JobEnd::Canceled {
                reason: "cancelled on request".into(),
            },
        );
        if finished.is_none() {
            return Err(ModelControlError::NoSuchJob(id));
        }
        self.changes.notify();
        Ok(())
    }

    fn set_downloads_allowed(&self, allowed: bool) -> Result<(), ModelControlError> {
        let mut downloads = lock(&self.downloads);
        if *downloads == DownloadPolicy::Locked {
            return if allowed {
                Err(ModelControlError::DownloadsLocked)
            } else {
                Ok(())
            };
        }
        *downloads = if allowed {
            DownloadPolicy::Allowed
        } else {
            DownloadPolicy::Off
        };
        drop(downloads);
        self.changes.notify();
        Ok(())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A [`DeviceDepth`] that keeps its values in host memory and counts its
/// downloads.
#[derive(Debug)]
pub struct FakeDeviceDepth {
    values: Arc<[f32]>,
    downloads: AtomicUsize,
}

impl FakeDeviceDepth {
    /// Device depth with `values`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::testing::FakeDeviceDepth;
    ///
    /// assert_eq!(FakeDeviceDepth::new(vec![1.0]).downloads(), 0);
    /// ```
    #[must_use]
    pub fn new(values: Vec<f32>) -> Self {
        Self {
            values: values.into(),
            downloads: AtomicUsize::new(0),
        }
    }

    /// The number of downloads of the values so far.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DeviceDepth, testing::FakeDeviceDepth};
    ///
    /// let depth = FakeDeviceDepth::new(vec![1.0]);
    /// depth.download();
    /// assert_eq!(depth.downloads(), 1);
    /// ```
    #[must_use]
    pub fn downloads(&self) -> usize {
        self.downloads.load(Ordering::SeqCst)
    }
}

impl DeviceDepth for FakeDeviceDepth {
    fn len(&self) -> usize {
        self.values.len()
    }

    fn download(&self) -> Arc<[f32]> {
        self.downloads.fetch_add(1, Ordering::SeqCst);
        Arc::clone(&self.values)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The error that a failing [`FakeDeviceFrame`] returns from every
/// download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the fake device frame cannot be downloaded")]
pub struct FakeDownloadError;

/// A [`DeviceFrame`] that keeps its pixels in host memory and counts its
/// downloads.
#[derive(Debug)]
pub struct FakeDeviceFrame {
    dimensions: Dimensions,
    format: PixelFormat,
    /// The packed pixels, or `None` for a frame whose downloads fail.
    pixels: Option<Vec<u8>>,
    downloads: AtomicUsize,
    thumbnail: Option<Arc<Self>>,
}

impl FakeDeviceFrame {
    /// Gives the frame `thumbnail`, which previews read in place of the
    /// frame when it is wide enough.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DeviceFrame, Dimensions, PixelFormat, testing::FakeDeviceFrame};
    ///
    /// let thumbnail = FakeDeviceFrame::new(Dimensions::new(1, 1)?, PixelFormat::Rgb8, vec![9; 3]);
    /// let frame = FakeDeviceFrame::new(Dimensions::new(2, 2)?, PixelFormat::Rgb8, vec![1; 12])
    ///     .with_thumbnail(thumbnail);
    /// assert!(frame.thumbnail().is_some());
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn with_thumbnail(mut self, thumbnail: Self) -> Self {
        self.thumbnail = Some(Arc::new(thumbnail));
        self
    }

    /// A device frame with packed `pixels` in `format`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat, testing::FakeDeviceFrame};
    ///
    /// let frame = FakeDeviceFrame::new(Dimensions::new(1, 1)?, PixelFormat::Rgb8, vec![1, 2, 3]);
    /// assert_eq!(frame.downloads(), 0);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn new(dimensions: Dimensions, format: PixelFormat, pixels: Vec<u8>) -> Self {
        Self {
            dimensions,
            format,
            pixels: Some(pixels),
            downloads: AtomicUsize::new(0),
            thumbnail: None,
        }
    }

    /// A device frame whose downloads fail with [`FakeDownloadError`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame, testing::FakeDeviceFrame};
    ///
    /// let device = FakeDeviceFrame::failing(Dimensions::new(1, 1)?, PixelFormat::Rgba8);
    /// assert!(
    ///     VideoFrame::on_device(Arc::new(device), 0, 0)
    ///         .data()
    ///         .is_err()
    /// );
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn failing(dimensions: Dimensions, format: PixelFormat) -> Self {
        Self {
            dimensions,
            format,
            pixels: None,
            downloads: AtomicUsize::new(0),
            thumbnail: None,
        }
    }

    /// The number of downloads of the frame so far.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{Dimensions, PixelFormat, VideoFrame, testing::FakeDeviceFrame};
    ///
    /// let device = Arc::new(FakeDeviceFrame::new(
    ///     Dimensions::new(1, 1)?,
    ///     PixelFormat::Rgb8,
    ///     vec![1, 2, 3],
    /// ));
    /// VideoFrame::on_device(device.clone(), 0, 0).data()?;
    /// assert_eq!(device.downloads(), 1);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn downloads(&self) -> usize {
        self.downloads.load(Ordering::SeqCst)
    }
}

impl DeviceFrame for FakeDeviceFrame {
    fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    fn format(&self) -> PixelFormat {
        self.format
    }

    fn download(&self) -> Result<Vec<u8>, ErrorCause> {
        self.downloads.fetch_add(1, Ordering::SeqCst);
        self.pixels
            .clone()
            .ok_or_else(|| ErrorCause::new(FakeDownloadError))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn thumbnail(&self) -> Option<Arc<dyn DeviceFrame>> {
        self.thumbnail
            .clone()
            .map(|thumbnail| thumbnail as Arc<dyn DeviceFrame>)
    }
}
