// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, Mutex};

use tracing::{debug, info, warn};

use crate::{
    CaptureFormat, DepthError, DepthEstimator, DepthMap, FrameRate, OutputDevice,
    PipelineController, SinkError, SinkInfo, SourceError, SourceInfo, VideoFrame, VideoSink,
    VideoSource,
    source_state::{SourceGeneration, SourceStep},
};

/// [`VideoSource`] decorator that supports runtime source switching and idle
/// waiting (for socket-activated start-up before a camera is selected).
pub struct DynamicVideoSource {
    current: Option<Box<dyn VideoSource>>,
    /// The source generation of `current`.
    generation: SourceGeneration,
    controller: PipelineController,
}

impl DynamicVideoSource {
    /// Creates a dynamic source with an optional initial [`VideoSource`] wired
    /// to `controller`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DynamicVideoSource, EffectConfig, EffectRegistry, PipelineController, SinkInfo, VideoSource,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Output".into(),
    ///     },
    /// )?;
    /// controller.request_shutdown();
    /// let mut src = DynamicVideoSource::new(None, controller);
    /// assert_eq!(src.next_frame()?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(initial: Option<Box<dyn VideoSource>>, controller: PipelineController) -> Self {
        Self {
            current: initial,
            generation: controller.current_source_generation(),
            controller,
        }
    }
}

impl VideoSource for DynamicVideoSource {
    fn info(&self) -> Option<SourceInfo> {
        self.current
            .as_ref()
            .and_then(|src| src.info())
            .or_else(|| self.controller.status().source)
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        loop {
            match self.controller.next_source_step(self.current.is_some()) {
                SourceStep::Shutdown => return Ok(None),
                SourceStep::Release => {
                    info!("released the video source while the camera is stopped");
                    self.current = None;
                    self.controller.source_released();
                    continue;
                }
                SourceStep::Switch(replacement, generation) => {
                    if let Some(info) = replacement.info() {
                        info!(source = %info.name, "activated switched video source");
                    }
                    self.current = Some(replacement);
                    self.generation = generation;
                    self.controller.source_switched();
                }
                SourceStep::Read => {}
            }

            let Some(source) = self.current.as_mut() else {
                continue;
            };
            let waits = match source.next_frame() {
                Ok(Some(frame)) => return Ok(Some(frame.with_source_generation(self.generation))),
                Ok(None) => {
                    self.current = None;
                    self.controller.source_ended(self.generation)
                }
                Err(err) => {
                    warn!(error = %err, "the video source failed");
                    self.current = None;
                    self.controller.source_failed(self.generation, &err)
                }
            };
            if !waits {
                return Ok(None);
            }
            debug!("video source ended; waiting for another source");
        }
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.current.as_ref().and_then(|source| source.frame_rate())
    }

    fn capture_format(&self) -> Option<CaptureFormat> {
        self.current
            .as_ref()
            .and_then(|source| source.capture_format())
    }
}

/// [`DepthEstimator`] decorator that supports runtime model switching through
/// [`PipelineController`].
pub struct DynamicDepthEstimator {
    current: Option<Box<dyn DepthEstimator>>,
    controller: PipelineController,
}

impl DynamicDepthEstimator {
    /// Creates a dynamic depth estimator with an optional initial backend wired
    /// to `controller`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DepthEstimator, Dimensions, DynamicDepthEstimator, EffectConfig, EffectRegistry,
    ///     PipelineController, PixelFormat, SinkInfo, VideoFrame, testing::FakeDepthEstimator,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Output".into(),
    ///     },
    /// )?;
    /// let mut est = DynamicDepthEstimator::new(
    ///     Some(Box::new(FakeDepthEstimator::constant(2.0, 500.0))),
    ///     controller,
    /// );
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 1, vec![0; 3])?;
    /// assert_eq!(est.estimate(&frame)?.values_meters(), &[2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(initial: Option<Box<dyn DepthEstimator>>, controller: PipelineController) -> Self {
        Self {
            current: initial,
            controller,
        }
    }
}

impl DynamicDepthEstimator {
    /// Makes an estimator that was installed since the last call the current
    /// one.
    fn adopt_installed(&mut self) {
        if let Some(replacement) = self.controller.take_pending_estimator() {
            info!("activated switched depth estimator model");
            self.current = Some(replacement);
        }
    }
}

impl DepthEstimator for DynamicDepthEstimator {
    fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
        self.adopt_installed();

        let Some(ref mut estimator) = self.current else {
            return Err(DepthError::NoModelLoaded);
        };

        estimator.estimate(frame)
    }

    fn reset(&mut self) {
        if let Some(ref mut estimator) = self.current {
            estimator.reset();
        }
    }

    fn release(&mut self) {
        // An installed estimator has already loaded its model, and the
        // estimator that it replaces is dropped here.
        self.adopt_installed();
        if let Some(ref mut estimator) = self.current {
            estimator.release();
        }
    }
}

/// [`VideoSink`] that opens its underlying sink when the first frame is
/// published. The pipeline publishes a frame only once an effect can produce
/// output, so the output device does not exist before then. Through
/// [`DeferredVideoSink::device`], another thread can close the device and keep
/// it closed, for example while the camera is stopped.
pub struct DeferredVideoSink<K, F> {
    info: SinkInfo,
    open: F,
    slot: Arc<Mutex<OutputSlot<K>>>,
}

/// The underlying sink of a [`DeferredVideoSink`].
enum OutputSlot<K> {
    /// The device is closed and stays closed.
    Disabled,
    /// The device is closed and opens for the next frame.
    Closed,
    /// The device is open.
    Open(K),
}

impl<K> OutputSlot<K> {
    fn enable(&mut self) {
        if matches!(self, Self::Disabled) {
            *self = Self::Closed;
        }
    }

    fn disable(&mut self) {
        if matches!(std::mem::replace(self, Self::Disabled), Self::Open(_)) {
            info!("closed the output device");
        }
    }
}

impl<K: VideoSink> OutputSlot<K> {
    fn stand_by(&mut self) {
        if let Self::Open(sink) = self {
            sink.forget_frame();
        }
    }
}

impl<K: VideoSink> OutputDevice for Mutex<OutputSlot<K>> {
    fn enable(&self) {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .enable();
    }

    fn disable(&self) {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .disable();
    }

    fn stand_by(&self) {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stand_by();
    }
}

impl<K, F> DeferredVideoSink<K, F>
where
    K: VideoSink + 'static,
    F: FnMut() -> Result<K, SinkError> + Send,
{
    /// Creates a sink that reports `info` and calls `open` to create the
    /// underlying sink when the first frame arrives.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DeferredVideoSink, Dimensions, PixelFormat, SinkInfo, VideoFrame, VideoSink,
    ///     testing::SpyVideoSink,
    /// };
    ///
    /// let info = SinkInfo {
    ///     name: "out".into(),
    ///     description: "Output".into(),
    /// };
    /// let mut sink = DeferredVideoSink::new(info, || Ok(SpyVideoSink::new("out", "Output")));
    /// assert!(!sink.is_open());
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 1, vec![0; 3])?;
    /// sink.publish_frame(&frame)?;
    /// assert!(sink.is_open());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(info: SinkInfo, open: F) -> Self {
        Self {
            info,
            open,
            slot: Arc::new(Mutex::new(OutputSlot::Closed)),
        }
    }

    /// Returns whether the underlying sink is open.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DeferredVideoSink, SinkInfo, testing::SpyVideoSink};
    ///
    /// let info = SinkInfo {
    ///     name: "out".into(),
    ///     description: "Output".into(),
    /// };
    /// let sink = DeferredVideoSink::new(info, || Ok(SpyVideoSink::new("out", "Output")));
    /// assert!(!sink.is_open());
    /// ```
    #[must_use]
    pub fn is_open(&self) -> bool {
        matches!(*self.lock(), OutputSlot::Open(_))
    }

    /// Returns a handle that closes and reopens the underlying device from
    /// another thread. While the device is disabled, published frames are
    /// dropped.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DeferredVideoSink, Dimensions, PixelFormat, SinkInfo, VideoFrame, VideoSink,
    ///     testing::SpyVideoSink,
    /// };
    ///
    /// let info = SinkInfo {
    ///     name: "out".into(),
    ///     description: "Output".into(),
    /// };
    /// let mut sink = DeferredVideoSink::new(info, || Ok(SpyVideoSink::new("out", "Output")));
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 1, vec![0; 3])?;
    /// sink.publish_frame(&frame)?;
    ///
    /// sink.device().disable();
    /// sink.publish_frame(&frame)?;
    /// assert!(!sink.is_open());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn device(&self) -> Arc<dyn OutputDevice> {
        Arc::clone(&self.slot) as Arc<dyn OutputDevice>
    }

    /// Creates the underlying sink now, so its consumers find the device
    /// before the first frame. A device that is disabled or already open
    /// stays as it is.
    ///
    /// # Errors
    ///
    /// Returns the [`SinkError`] of the function that creates the sink.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DeferredVideoSink, SinkInfo, testing::SpyVideoSink};
    ///
    /// let info = SinkInfo {
    ///     name: "out".into(),
    ///     description: "Output".into(),
    /// };
    /// let mut sink = DeferredVideoSink::new(info, || Ok(SpyVideoSink::new("out", "Output")));
    /// sink.open()?;
    /// assert!(sink.is_open());
    /// # Ok::<(), dp2_core::SinkError>(())
    /// ```
    pub fn open(&mut self) -> Result<(), SinkError> {
        let mut slot = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*slot, OutputSlot::Closed) {
            info!(sink = %self.info.name, "opening the output device");
            *slot = OutputSlot::Open((self.open)()?);
        }
        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, OutputSlot<K>> {
        self.slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<K, F> Drop for DeferredVideoSink<K, F> {
    fn drop(&mut self) {
        self.slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .disable();
    }
}

impl<K, F> VideoSink for DeferredVideoSink<K, F>
where
    K: VideoSink + 'static,
    F: FnMut() -> Result<K, SinkError> + Send,
{
    fn info(&self) -> SinkInfo {
        self.info.clone()
    }

    fn publish_frame(&mut self, frame: &VideoFrame) -> Result<(), SinkError> {
        self.open()?;
        let mut slot = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &mut *slot {
            OutputSlot::Open(sink) => sink.publish_frame(frame),
            OutputSlot::Disabled | OutputSlot::Closed => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        time::Duration,
    };

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::{
        ActiveModel, AsyncDepthEstimator, CameraState, Colormap, CompletedDepth, DepthMapConfig,
        DepthRange, Dimensions, EffectConfig, EffectRegistry, EndOfStream, ErrorCause,
        EstimatorSink, ExecutionProvider, ModelControl, ModelId, Pipeline, PipelineBuilder,
        PixelFormat, PreviewStage, PreviewWidth, SinkInfo, SourceName, SourceTarget, StepOutcome,
        Submission,
        testing::{
            FakeClock, FakeDepthEstimator, FakeModelControl, FakeSourceFactory, FakeVideoSource,
            SpyObserver, SpyVideoSink,
        },
    };

    #[test]
    fn dynamic_pipeline_switches_source_model_and_captures_preview()
    -> Result<(), Box<dyn std::error::Error>> {
        let dims = Dimensions::new(4, 2)?;
        let frame_a = VideoFrame::packed(dims, PixelFormat::Rgb8, 1, 1, vec![10; 24])?;
        let frame_b = VideoFrame::packed(dims, PixelFormat::Rgb8, 2, 2, vec![90; 24])?;

        let source_factory = Arc::new(FakeSourceFactory::new());
        source_factory.register_frames("cam0", "Camera 0", vec![frame_a]);
        source_factory.register_frames("cam1", "Camera 1", vec![frame_b]);

        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("s", "Depth Pro 2 S", "24M", 1.0);
        model_control.register_constant("b", "Depth Pro 2 B", "97M", 4.0);

        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::DepthMap(DepthMapConfig {
                colormap: Colormap::Grayscale,
                range: Some(DepthRange::new(1.0, 4.0)?),
                invert: false,
            }),
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )
        .sources(source_factory)
        .models(model_control.clone())
        .build()?;
        model_control.set_sink(Arc::new(controller.clone()));

        controller.switch_source(&SourceTarget::named("cam0")?)?;
        controller.select_model(&ModelId::new("s"))?;

        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            DynamicDepthEstimator::new(None, controller.clone()),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        assert_eq!(pipeline.step()?, StepOutcome::Processed);
        let preview1 = controller
            .preview_frame(PreviewStage::Output, PreviewWidth::MIN)?
            .expect("preview should exist after first frame");
        assert_eq!(preview1.dimensions, dims);
        assert_eq!(preview1.rgba, [255, 255, 255, 255].repeat(8));

        controller.switch_source(&SourceTarget::named("cam1")?)?;
        let previews_after_switch = [PreviewStage::Input, PreviewStage::Output]
            .map(|stage| controller.preview_frame(stage, PreviewWidth::MIN));
        assert_eq!(previews_after_switch, [Ok(None), Ok(None)]);
        controller.select_model(&ModelId::new("b"))?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        let preview2 = controller
            .preview_frame(PreviewStage::Output, PreviewWidth::MIN)?
            .expect("preview should update after second frame");
        assert_eq!(preview2.rgba, [0, 0, 0, 255].repeat(8));
        assert_eq!(
            controller.status().source.map(|source| source.name),
            Some(SourceName::new("cam1")?)
        );
        assert_eq!(
            controller.status().active_model.map(|model| model.id),
            Some(ModelId::new("b"))
        );
        Ok(())
    }

    fn passthrough_builder(
        frames_per_source: usize,
    ) -> Result<PipelineBuilder, Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let frames = |seq_base: u64| -> Result<Vec<VideoFrame>, crate::FrameError> {
            (0..frames_per_source as u64)
                .map(|i| VideoFrame::packed(dims, PixelFormat::Rgb8, 0, seq_base + i, vec![0; 6]))
                .collect()
        };
        let source_factory = Arc::new(FakeSourceFactory::new());
        source_factory.register_frames("cam0", "Camera 0", frames(0)?);
        source_factory.register_frames("cam1", "Camera 1", frames(100)?);

        Ok(PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )
        .sources(source_factory))
    }

    #[test]
    fn switching_source_restarts_frame_rate_measurement() -> Result<(), Box<dyn std::error::Error>>
    {
        let controller = passthrough_builder(2)?.build()?;
        let clock = FakeClock::with_step(Duration::from_millis(5));
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            clock.clone(),
            controller.clone(),
        );

        controller.switch_source(&SourceTarget::named("cam0")?)?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        controller.switch_source(&SourceTarget::named("cam1")?)?;
        clock.advance(Duration::from_secs(10));
        assert_eq!(pipeline.step()?, StepOutcome::Processed);
        let first = controller.status().current_fps;

        assert_eq!(pipeline.step()?, StepOutcome::Processed);
        assert_eq!(
            (first, controller.status().current_fps),
            (None, Some(100.0))
        );
        Ok(())
    }

    /// Returns a controller reading `frames` from "cam0" with `effect`
    /// requested and a [`FakeModelControl`] that has not installed a model.
    fn controller_without_model(
        effect: EffectConfig,
        frames: Vec<VideoFrame>,
    ) -> Result<PipelineController, Box<dyn std::error::Error>> {
        let source_factory = Arc::new(FakeSourceFactory::new());
        source_factory.register_frames("cam0", "Camera 0", frames);
        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("s", "Depth Pro 2 S", "24M", 1.0);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            effect,
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )
        .sources(source_factory)
        .models(model_control.clone())
        .build()?;
        model_control.set_sink(Arc::new(controller.clone()));
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        Ok(controller)
    }

    fn grey_depth_map() -> EffectConfig {
        EffectConfig::DepthMap(DepthMapConfig {
            colormap: Colormap::Grayscale,
            range: Some(DepthRange::new(1.0, 4.0).expect("1 m to 4 m is a valid range")),
            invert: false,
        })
    }

    #[test]
    fn a_depth_effect_runs_without_a_known_depth_until_a_model_is_installed()
    -> Result<(), Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let frame = |seq| VideoFrame::packed(dims, PixelFormat::Rgb8, 0, seq, vec![9; 6]);
        let controller = controller_without_model(grey_depth_map(), vec![frame(1)?, frame(2)?])?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            DynamicDepthEstimator::new(None, controller.clone()),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        let before = (pipeline.step()?, controller.status().state);
        controller.select_model(&ModelId::new("s"))?;
        let after = (pipeline.step()?, controller.status().state);

        let (_source, sink, _estimator) = pipeline.into_parts();
        // Without a known depth the depth map is black, and the model's
        // depth of one metre is white.
        let output = |seq, grey| VideoFrame::packed(dims, PixelFormat::Rgb8, 0, seq, vec![grey; 6]);
        assert_eq!(
            (before, after, sink.frames()),
            (
                (StepOutcome::Processed, CameraState::WaitingForModel),
                (StepOutcome::Processed, CameraState::Streaming),
                &[output(1, 0)?, output(2, 255)?][..],
            )
        );
        Ok(())
    }

    #[test]
    fn a_depth_effect_is_rejected_until_a_model_is_installed()
    -> Result<(), Box<dyn std::error::Error>> {
        let controller = controller_without_model(EffectConfig::Passthrough, Vec::new())?;

        let rejected = controller.set_effect(grey_depth_map());
        let unchanged = controller.status();
        controller.select_model(&ModelId::new("s"))?;
        let accepted = controller.set_effect(grey_depth_map());

        assert_matches!(
            rejected,
            Err(crate::EffectError::ModelRequired(id)) if id.as_ref() == "depth-map"
        );
        assert_eq!(
            (
                unchanged.active_effect,
                accepted?,
                controller.status().active_effect,
            ),
            (
                EffectConfig::Passthrough,
                grey_depth_map(),
                grey_depth_map()
            )
        );
        Ok(())
    }

    #[test]
    fn selecting_the_source_being_read_keeps_it_open() -> Result<(), Box<dyn std::error::Error>> {
        let controller = passthrough_builder(2)?.build()?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let queued = controller.source_generation();
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let while_queued = controller.source_generation();
        pipeline.step()?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;

        assert_eq!(
            (queued, while_queued, controller.source_generation()),
            (1, 1, 1)
        );
        Ok(())
    }

    type CountingSink = DeferredVideoSink<
        SpyVideoSink,
        Box<dyn FnMut() -> Result<SpyVideoSink, crate::SinkError> + Send>,
    >;

    /// A controller with a factory serving frames from "cam0" and "cam1", and
    /// a deferred sink that counts how often it opens its device.
    struct Stoppable {
        controller: PipelineController,
        factory: Arc<FakeSourceFactory>,
        opens: Arc<AtomicUsize>,
        sink: CountingSink,
    }

    fn stoppable_pipeline(frames: usize) -> Result<Stoppable, Box<dyn std::error::Error>> {
        stoppable_pipeline_with_device(frames, std::convert::identity)
    }

    fn stoppable_pipeline_with_device(
        frames: usize,
        wrap: impl FnOnce(Arc<dyn OutputDevice>) -> Arc<dyn OutputDevice>,
    ) -> Result<Stoppable, Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let factory = Arc::new(FakeSourceFactory::new());
        for name in ["cam0", "cam1"] {
            let frames = (0..frames as u64)
                .map(|seq| VideoFrame::packed(dims, PixelFormat::Rgb8, 0, seq, vec![0; 6]))
                .collect::<Result<Vec<_>, _>>()?;
            factory.register_frames(name, name, frames);
        }
        let opens = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&opens);
        let open: Box<dyn FnMut() -> Result<SpyVideoSink, crate::SinkError> + Send> =
            Box::new(move || {
                counter.fetch_add(1, Ordering::AcqRel);
                Ok(SpyVideoSink::new("dp2", "Depth"))
            });
        let info = SinkInfo {
            name: "dp2".into(),
            description: "Depth".into(),
        };
        let sink = DeferredVideoSink::new(info.clone(), open);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            info,
        )
        .sources(factory.clone())
        .output_device(wrap(sink.device()))
        .build()?;
        Ok(Stoppable {
            controller,
            factory,
            opens,
            sink,
        })
    }

    type EnableHook = Mutex<Option<Box<dyn FnOnce() + Send>>>;

    struct DeviceWithEnableHook {
        device: Arc<dyn OutputDevice>,
        before_enable: Arc<EnableHook>,
    }

    impl OutputDevice for DeviceWithEnableHook {
        fn enable(&self) {
            let hook = self
                .before_enable
                .lock()
                .expect("enable hook lock poisoned")
                .take();
            if let Some(hook) = hook {
                hook();
            }
            self.device.enable();
        }

        fn disable(&self) {
            self.device.disable();
        }

        fn stand_by(&self) {
            self.device.stand_by();
        }
    }

    #[test]
    fn stopping_releases_the_source_and_device_and_starting_reopens_them()
    -> Result<(), Box<dyn std::error::Error>> {
        let before_enable = Arc::new(EnableHook::default());
        let Stoppable {
            controller,
            factory,
            opens,
            sink,
        } = stoppable_pipeline_with_device(4, |device| {
            Arc::new(DeviceWithEnableHook {
                device,
                before_enable: Arc::clone(&before_enable),
            })
        })?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;

        controller.stop();
        let stopped = (
            controller.status().state,
            controller.preview_frame(PreviewStage::Output, PreviewWidth::MIN)?,
        );
        let (step_finished, finished) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let outcome = pipeline.step();
            let _ = step_finished.send(());
            (outcome, pipeline)
        });
        factory.wait_for_open_sources(0);
        let stopped_generation = controller.current_source_generation();
        let restart = controller.clone();
        *before_enable.lock().expect("enable hook lock poisoned") = Some(Box::new(move || {
            // The worker cannot finish its step until the replacement is
            // queued. Wait only if Start has already made it current.
            if restart.current_source_generation() != stopped_generation {
                finished
                    .recv()
                    .expect("the restarted pipeline finished its step");
            }
        }));
        controller.start()?;
        let (outcome, pipeline) = worker.join().expect("pipeline thread panicked");
        let (_source, sink, _estimator) = pipeline.into_parts();

        assert_eq!(
            (
                stopped,
                outcome?,
                opens.load(Ordering::Acquire),
                sink.is_open(),
                controller.status().state,
            ),
            (
                (CameraState::Stopped, None),
                StepOutcome::Processed,
                2,
                true,
                CameraState::Streaming
            )
        );
        Ok(())
    }

    #[test]
    fn a_deferred_sink_opens_on_request_unless_its_device_is_disabled()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            opens, mut sink, ..
        } = stoppable_pipeline(1)?;

        sink.open()?;
        sink.open()?;
        let opened = (opens.load(Ordering::Acquire), sink.is_open());
        sink.device().disable();
        sink.open()?;

        assert_eq!(
            (opened, opens.load(Ordering::Acquire), sink.is_open()),
            ((1, true), 1, false)
        );
        Ok(())
    }

    struct ForgetfulSink(Arc<AtomicUsize>);

    impl VideoSink for ForgetfulSink {
        fn info(&self) -> SinkInfo {
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            }
        }

        fn publish_frame(&mut self, _: &VideoFrame) -> Result<(), crate::SinkError> {
            Ok(())
        }

        fn forget_frame(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn a_device_on_standby_stays_open_and_its_sink_forgets_its_frame()
    -> Result<(), Box<dyn std::error::Error>> {
        let forgotten = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&forgotten);
        let mut sink =
            DeferredVideoSink::new(ForgetfulSink(Arc::clone(&counter)).info(), move || {
                Ok(ForgetfulSink(Arc::clone(&counter)))
            });
        let device = sink.device();
        let frame =
            VideoFrame::packed(Dimensions::new(2, 1)?, PixelFormat::Rgb8, 0, 0, vec![0; 6])?;

        device.stand_by();
        let closed = forgotten.load(Ordering::Acquire);
        sink.publish_frame(&frame)?;
        device.stand_by();

        assert_eq!(
            (closed, forgotten.load(Ordering::Acquire), sink.is_open()),
            (0, 1, true)
        );
        Ok(())
    }

    #[test]
    fn a_camera_on_standby_keeps_its_device_and_wakes_with_its_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            opens,
            sink,
            ..
        } = stoppable_pipeline(4)?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;

        controller.stand_by();
        let standby = (
            controller.status().state,
            controller.preview_frame(PreviewStage::Output, PreviewWidth::MIN)?,
        );
        controller.wake()?;
        let woken = pipeline.step()?;

        let (_source, sink, _estimator) = pipeline.into_parts();
        assert_eq!(
            (
                standby,
                woken,
                opens.load(Ordering::Acquire),
                sink.is_open(),
                controller.status().state,
            ),
            (
                (CameraState::Standby, None),
                StepOutcome::Processed,
                1,
                true,
                CameraState::Streaming
            )
        );
        Ok(())
    }

    #[test]
    fn a_preview_lease_keeps_the_source_open_while_the_camera_is_off()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            factory,
            opens,
            sink,
        } = stoppable_pipeline(4)?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;
        let lease = controller.lease_input()?;

        controller.stop();
        let previewed = pipeline.step()?;
        let while_stopped = (
            controller.status().state,
            controller
                .preview_frame(PreviewStage::Input, PreviewWidth::MIN)?
                .is_some(),
            controller.preview_frame(PreviewStage::Output, PreviewWidth::MIN)?,
            factory.open_sources(),
        );
        controller.start()?;
        let resumed = pipeline.step()?;
        drop(lease);

        assert_eq!(
            (
                previewed,
                while_stopped,
                resumed,
                factory.open_sources(),
                opens.load(Ordering::Acquire),
                controller.status().state,
            ),
            (
                StepOutcome::Previewed,
                (CameraState::Stopped, true, None, 1),
                StepOutcome::Processed,
                1,
                2,
                CameraState::Streaming
            )
        );
        Ok(())
    }

    #[test]
    fn a_preview_lease_on_a_stopped_camera_opens_the_selected_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            factory,
            opens,
            sink,
        } = stoppable_pipeline(4)?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;
        controller.stop();

        let lease = controller.lease_input()?;
        let previewed = pipeline.step()?;
        let input = controller
            .preview_frame(PreviewStage::Input, PreviewWidth::MIN)?
            .is_some();
        drop(lease);
        let after_release = controller
            .preview_frame(PreviewStage::Input, PreviewWidth::MIN)?
            .is_some();

        assert_eq!(
            (
                previewed,
                input,
                after_release,
                factory.open_sources(),
                opens.load(Ordering::Acquire),
                controller.status().state,
            ),
            (
                StepOutcome::Previewed,
                true,
                false,
                1,
                1,
                CameraState::Stopped
            )
        );
        Ok(())
    }

    #[test]
    fn a_model_selected_on_demand_loads_when_a_frame_needs_depth()
    -> Result<(), Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let factory = Arc::new(FakeSourceFactory::new());
        let frames = (0..3)
            .map(|seq| VideoFrame::packed(dims, PixelFormat::Rgb8, 0, seq, vec![0; 6]))
            .collect::<Result<Vec<_>, _>>()?;
        factory.register_frames("cam0", "cam0", frames);
        let models = Arc::new(FakeModelControl::new());
        let small = ModelId::new("s");
        models.register_constant(small.as_str(), "Small", "1 MB", 2.0);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory)
        .models(models.clone())
        .build()?;
        models.set_sink(Arc::new(controller.clone()));
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            DynamicDepthEstimator::new(None, controller.clone()),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        let deferred = controller.select_model_on_demand(&small)?.is_none();
        pipeline.step()?;
        let selected = (controller.status().active_model, models.snapshot().jobs);
        controller.set_effect(EffectConfig::DepthMap(DepthMapConfig {
            colormap: Colormap::Grayscale,
            range: None,
            invert: false,
        }))?;
        pipeline.step()?;

        assert_eq!(
            (deferred, selected, controller.status().active_model),
            (
                true,
                (
                    Some(ActiveModel {
                        id: small.clone(),
                        execution_provider: None,
                    }),
                    Vec::new()
                ),
                Some(ActiveModel {
                    id: small,
                    execution_provider: Some(ExecutionProvider::Cpu),
                })
            )
        );
        Ok(())
    }

    /// An estimator that counts its releases under `name`.
    struct Releasable {
        name: &'static str,
        released: Arc<Mutex<Vec<&'static str>>>,
    }

    impl DepthEstimator for Releasable {
        fn estimate(&mut self, _: &VideoFrame) -> Result<DepthMap, DepthError> {
            Err(DepthError::NoModelLoaded)
        }

        fn reset(&mut self) {}

        fn release(&mut self) {
            self.released
                .lock()
                .expect("the release list is not poisoned")
                .push(self.name);
        }
    }

    #[test]
    fn a_release_reaches_the_estimator_that_was_installed_last()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable { controller, .. } = stoppable_pipeline(1)?;
        let released = Arc::new(Mutex::new(Vec::new()));
        let estimator = |name| -> Box<dyn DepthEstimator> {
            Box::new(Releasable {
                name,
                released: Arc::clone(&released),
            })
        };
        let model = ActiveModel {
            id: ModelId::new("s"),
            execution_provider: Some(ExecutionProvider::Cpu),
        };
        let mut dynamic = DynamicDepthEstimator::new(Some(estimator("first")), controller.clone());

        dynamic.release();
        controller.install_estimator(model, estimator("second"));
        dynamic.release();

        assert_eq!(
            *released.lock().expect("the release list is not poisoned"),
            ["first", "second"]
        );
        Ok(())
    }

    struct StoppingEstimator {
        controller: PipelineController,
        inner: FakeDepthEstimator,
        restart: bool,
    }

    impl DepthEstimator for StoppingEstimator {
        fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
            if self.inner.estimate_calls() == 1 {
                self.controller.stop();
                if self.restart {
                    self.controller.start().expect("the test camera restarts");
                }
            }
            self.inner.estimate(frame)
        }

        fn reset(&mut self) {
            DepthEstimator::reset(&mut self.inner);
        }
    }

    #[rstest]
    #[case::stop(false)]
    #[case::restart(true)]
    fn a_frame_that_finishes_after_stop_is_dropped(
        #[case] restart: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller, sink, ..
        } = stoppable_pipeline(2)?;
        controller.set_effect(grey_depth_map())?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            StoppingEstimator {
                controller: controller.clone(),
                inner: FakeDepthEstimator::constant(1.0, 500.0),
                restart,
            },
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        let first = pipeline.step()?;
        let interrupted = pipeline.step()?;

        let (_source, sink, _estimator) = pipeline.into_parts();
        assert_eq!(
            (
                [first, interrupted],
                controller.status().frames_processed,
                controller.preview_frame(PreviewStage::Output, PreviewWidth::MIN)?,
                sink.is_open(),
            ),
            (
                [StepOutcome::Processed, StepOutcome::Dropped],
                1,
                None,
                false
            )
        );
        Ok(())
    }

    #[derive(Default)]
    struct LateDepth {
        pending: VecDeque<CompletedDepth>,
    }

    impl AsyncDepthEstimator for LateDepth {
        fn submit(&mut self, frame: &Arc<VideoFrame>) -> Submission {
            let mut estimator = FakeDepthEstimator::constant(1.0, 500.0);
            let Submission::Completed(done) = estimator.submit(frame) else {
                panic!("the fake estimator completes inside submit");
            };
            self.pending.push_back(done);
            Submission::Taken
        }

        fn poll(&mut self) -> Option<CompletedDepth> {
            if self.pending.len() < 2 {
                return None;
            }
            self.pending.pop_front()
        }

        fn reset(&mut self) {}
    }

    #[test]
    fn a_late_depth_result_cannot_match_a_reused_sequence_after_restart()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller, sink, ..
        } = stoppable_pipeline(3)?;
        controller.set_effect(grey_depth_map())?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            LateDepth::default(),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        let preview = |controller: &PipelineController| {
            controller
                .preview_frame(PreviewStage::Output, PreviewWidth::MIN)
                .map(|frame| frame.map(|frame| frame.rgba))
        };
        let before_stop = pipeline.step()?;
        controller.stop();
        controller.start()?;
        let after_start = pipeline.step()?;
        let stale_result = pipeline.step()?;
        let stale_preview = preview(&controller)?;
        let fresh_result = pipeline.step()?;
        let fresh_preview = preview(&controller)?;

        // The estimator's depth of one metre is white. A frame without a
        // known depth is black, which is what the frame shows while the only
        // finished result describes a frame from before the restart.
        let grey = |level: u8| Some([level, level, level, 255].repeat(2));
        assert_eq!(
            (
                [before_stop, after_start, stale_result, fresh_result],
                stale_preview,
                fresh_preview
            ),
            ([StepOutcome::Processed; 4], grey(0), grey(255))
        );
        Ok(())
    }

    struct RestartingSource {
        controller: PipelineController,
        inner: FakeVideoSource,
        replacement: SourceTarget,
    }

    impl VideoSource for RestartingSource {
        fn info(&self) -> Option<SourceInfo> {
            self.inner.info()
        }

        fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
            let old_frame = self.inner.next_frame()?;
            self.controller.stop();
            self.controller.switch_source(&self.replacement)?;
            self.controller.start()?;
            Ok(old_frame)
        }

        fn frame_rate(&self) -> Option<crate::FrameRate> {
            self.inner.frame_rate()
        }
    }

    #[test]
    fn a_read_that_returns_after_restart_cannot_replace_the_input_preview()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller, sink, ..
        } = stoppable_pipeline(1)?;
        let frame = VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Rgb8,
            0,
            100,
            vec![7; 6],
        )?;
        let old = RestartingSource {
            controller: controller.clone(),
            inner: FakeVideoSource::from_frames("old", "Old", vec![frame]),
            replacement: SourceTarget::named("cam0")?,
        };
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(Some(Box::new(old)), controller.clone()),
            sink,
            FakeDepthEstimator::constant(1.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        let outcome = pipeline.step()?;
        let input = controller.preview_frame(PreviewStage::Input, PreviewWidth::MIN)?;
        let output = controller.preview_frame(PreviewStage::Output, PreviewWidth::MIN)?;
        let next = pipeline.step()?;

        assert_eq!(
            (outcome, input, output, next),
            (StepOutcome::Dropped, None, None, StepOutcome::Processed)
        );
        Ok(())
    }

    #[test]
    fn a_source_that_cannot_be_opened_keeps_the_camera_stopped()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            factory,
            ..
        } = stoppable_pipeline(1)?;
        let video = controller.import_video(std::path::Path::new("/tmp/clip.webm"), true)?;
        controller.stop();
        crate::SourceFactory::remove_video(factory.as_ref(), &video.name)?;

        let started = controller.start();

        assert_matches!(started, Err(crate::SourceError::UnknownSource(name)) if name == video.name);
        assert_eq!(controller.status().state, CameraState::Stopped);
        Ok(())
    }

    #[test]
    fn a_source_chosen_while_stopped_opens_when_the_camera_starts()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            factory,
            ..
        } = stoppable_pipeline(1)?;
        controller.stop();

        let chosen = controller.switch_source(&SourceTarget::named("cam1")?)?;
        let while_stopped = (controller.source_generation(), factory.open_sources());
        controller.start()?;

        assert_eq!(
            (
                chosen.name,
                while_stopped,
                (controller.source_generation(), factory.open_sources()),
                controller.status().source.map(|source| source.name),
            ),
            (
                SourceName::new("cam1")?,
                (1, 0),
                (2, 1),
                Some(SourceName::new("cam1")?)
            )
        );
        Ok(())
    }

    #[test]
    fn stopping_the_camera_while_a_source_opens_leaves_it_closed()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            factory,
            ..
        } = stoppable_pipeline(1)?;
        let stopper = controller.clone();
        factory.on_next_open(move || stopper.stop());

        let chosen = controller.switch_source(&SourceTarget::named("cam1")?)?;

        assert_eq!(
            (
                chosen.name,
                controller.status().state,
                factory.open_sources(),
                controller.status().source.map(|source| source.name),
            ),
            (
                SourceName::new("cam1")?,
                CameraState::Stopped,
                0,
                Some(SourceName::new("cam1")?)
            )
        );
        Ok(())
    }

    #[test]
    fn the_status_waits_for_a_source_between_a_switch_and_its_first_frame()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller, sink, ..
        } = stoppable_pipeline(2)?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;
        let streaming = controller.status().state;

        controller.switch_source(&SourceTarget::named("cam1")?)?;
        // The frame thread takes the replacement before it reads a frame
        // from it, as `DynamicVideoSource::next_frame` does.
        let activated = matches!(controller.next_source_step(true), SourceStep::Switch(..));
        controller.source_switched();

        assert_eq!(
            (streaming, activated, controller.status().state),
            (CameraState::Streaming, true, CameraState::WaitingForSource)
        );
        Ok(())
    }

    #[test]
    fn a_source_that_opens_after_a_newer_request_is_discarded()
    -> Result<(), Box<dyn std::error::Error>> {
        let Stoppable {
            controller,
            factory,
            ..
        } = stoppable_pipeline(1)?;
        let newer = controller.clone();
        let target = SourceTarget::named("cam1")?;
        factory.on_next_open(move || {
            newer
                .switch_source(&target)
                .expect("the newer switch succeeds");
        });

        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let queued = match controller.next_source_step(false) {
            SourceStep::Switch(source, _) => Some(source),
            _ => None,
        };

        assert_eq!(
            (
                queued
                    .as_ref()
                    .and_then(|source| source.info().map(|info| info.name)),
                factory.open_sources(),
                controller.status().source.map(|source| source.name)
            ),
            (
                Some(SourceName::new("cam1")?),
                1,
                Some(SourceName::new("cam1")?)
            )
        );
        Ok(())
    }

    #[test]
    fn a_failed_source_ends_with_its_reason_and_the_pipeline_waits_for_another()
    -> Result<(), Box<dyn std::error::Error>> {
        let observer = Arc::new(SpyObserver::new());
        let controller = passthrough_builder(1)?
            .end_of_stream(EndOfStream::WaitForSource)
            .observer(observer.clone())
            .build()?;
        let frame =
            VideoFrame::packed(Dimensions::new(2, 1)?, PixelFormat::Rgb8, 0, 1, vec![0; 6])?;
        let mut failing = FakeVideoSource::from_frames("cam9", "Unplugged", vec![frame]);
        failing.push_error(SourceError::Backend(ErrorCause::new(
            std::io::Error::other("camera unplugged"),
        )));

        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(Some(Box::new(failing)), controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        let worker = std::thread::spawn(move || pipeline.run());

        let failed = observer.wait_for(|status| status.source_error.is_some());
        controller.switch_source(&SourceTarget::named("cam1")?)?;
        let recovered = observer.wait_for(|status| status.frames_processed == 2);
        controller.request_shutdown();
        let finished = worker.join().expect("pipeline thread panicked").map(|_| ());

        assert_eq!(
            (
                (failed.state, failed.source_error),
                recovered.source_error,
                finished
            ),
            (
                (
                    CameraState::WaitingForSource,
                    Some("video source error: camera unplugged".to_owned())
                ),
                None,
                Ok(())
            )
        );
        Ok(())
    }

    /// A controller whose factory serves `cam0` with one frame, and which
    /// waits for another source when one ends.
    fn reopening_pipeline(
        observer: &Arc<SpyObserver>,
    ) -> Result<(PipelineController, Arc<FakeSourceFactory>), Box<dyn std::error::Error>> {
        let factory = Arc::new(FakeSourceFactory::new());
        factory.register_frames("cam0", "Camera 0", vec![one_frame(1)?]);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )
        .sources(factory.clone())
        .end_of_stream(EndOfStream::WaitForSource)
        .observer(observer.clone())
        .build()?;
        Ok((controller, factory))
    }

    fn one_frame(sequence: u64) -> Result<VideoFrame, crate::FrameError> {
        VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Rgb8,
            0,
            sequence,
            vec![0; 6],
        )
    }

    #[test]
    fn a_lost_camera_opens_again_when_it_is_listed_again() -> Result<(), Box<dyn std::error::Error>>
    {
        let observer = Arc::new(SpyObserver::new());
        let (controller, factory) = reopening_pipeline(&observer)?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        let worker = std::thread::spawn(move || pipeline.run());

        // The camera's stream ends after its only frame, as when it is
        // unplugged.
        let lost = observer.wait_for(|status| {
            status.frames_processed == 1 && status.state == CameraState::WaitingForSource
        });
        factory.unregister("cam0");
        let while_absent = controller.reopen_lost_source()?;
        factory.register_frames("cam0", "Camera 0", vec![one_frame(2)?]);
        let reopened = controller.reopen_lost_source()?.map(|info| info.name);
        let recovered = observer.wait_for(|status| status.frames_processed == 2);
        controller.request_shutdown();
        let finished = worker.join().expect("pipeline thread panicked").map(|_| ());

        assert_eq!(
            (
                lost.state,
                while_absent,
                reopened,
                recovered.state,
                finished
            ),
            (
                CameraState::WaitingForSource,
                None,
                Some(SourceName::new("cam0")?),
                CameraState::Streaming,
                Ok(())
            )
        );
        Ok(())
    }

    #[test]
    fn a_camera_that_is_still_opening_is_not_opened_again() -> Result<(), Box<dyn std::error::Error>>
    {
        let observer = Arc::new(SpyObserver::new());
        let (controller, factory) = reopening_pipeline(&observer)?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;

        let reopened = controller.reopen_lost_source()?;

        assert_eq!((reopened, factory.open_sources()), (None, 1));
        Ok(())
    }

    #[test]
    fn idle_source_clears_frame_rate() -> Result<(), Box<dyn std::error::Error>> {
        let observer = Arc::new(SpyObserver::new());
        let controller = passthrough_builder(1)?
            .end_of_stream(EndOfStream::WaitForSource)
            .observer(observer.clone())
            .build()?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;

        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        let worker = std::thread::spawn(move || pipeline.run());

        let idle = observer.wait_for(|status| {
            status.state != CameraState::Exited
                && status.frames_processed == 1
                && status.current_fps.is_none()
        });
        controller.request_shutdown();
        worker.join().expect("pipeline thread panicked")?;

        assert_eq!(
            (idle.frames_processed, controller.status().current_fps),
            (1, None)
        );
        Ok(())
    }
}
