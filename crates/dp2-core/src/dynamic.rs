// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use tracing::{debug, info};

use crate::{
    DepthError, DepthEstimator, DepthMap, PipelineController, SinkError, SinkInfo, SourceError,
    SourceInfo, VideoFrame, VideoSink, VideoSource,
};

/// [`VideoSource`] decorator that supports runtime source switching and idle
/// waiting (for socket-activated start-up before a camera is selected).
pub struct DynamicVideoSource {
    current: Option<Box<dyn VideoSource>>,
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
    ///     DynamicVideoSource, EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     VideoSource,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "none".into(),
    ///         description: "No source".into(),
    ///     },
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
            controller,
        }
    }
}

impl VideoSource for DynamicVideoSource {
    fn info(&self) -> SourceInfo {
        self.current
            .as_ref()
            .map_or_else(|| self.controller.status().source, |src| src.info())
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        loop {
            if self.controller.is_shutdown_requested() {
                return Ok(None);
            }

            if let Some(replacement) = self.controller.take_pending_source() {
                info!(source = %replacement.info().name, "activated switched video source");
                self.current = Some(replacement);
                self.controller.request_depth_reset();
                self.controller.interrupt_frame_stream();
            }

            if let Some(ref mut source) = self.current {
                if let Some(frame) = source.next_frame()? {
                    self.controller.set_source_live(true);
                    return Ok(Some(frame));
                }
                self.controller.set_source_live(false);
                if self.controller.is_shutdown_requested() {
                    return Ok(None);
                }
                if self.controller.has_pending_source() {
                    debug!("old video source ended while replacement is queued");
                    self.current = None;
                    continue;
                }
                if !self.controller.stays_alive_when_idle() {
                    return Ok(None);
                }
                debug!("video source reached end-of-stream; waiting for new source");
                self.current = None;
                self.controller.interrupt_frame_stream();
            } else if !self.controller.wait_for_source_or_shutdown() {
                return Ok(None);
            }
        }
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
    ///     PipelineController, PixelFormat, SinkInfo, SourceInfo, VideoFrame,
    ///     testing::FakeDepthEstimator,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "Input".into(),
    ///     },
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

impl DepthEstimator for DynamicDepthEstimator {
    fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
        if let Some(replacement) = self.controller.take_pending_estimator() {
            info!("activated switched depth estimator model");
            self.current = Some(replacement);
        }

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
}

/// [`VideoSink`] that opens its underlying sink when the first frame is
/// published. The pipeline publishes a frame only once an effect can produce
/// output, so the output device does not exist before then.
pub struct DeferredVideoSink<K, F> {
    info: SinkInfo,
    open: F,
    sink: Option<K>,
}

impl<K, F> DeferredVideoSink<K, F>
where
    K: VideoSink,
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
    pub const fn new(info: SinkInfo, open: F) -> Self {
        Self {
            info,
            open,
            sink: None,
        }
    }

    /// Returns whether the underlying sink has been opened.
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
    pub const fn is_open(&self) -> bool {
        self.sink.is_some()
    }
}

impl<K, F> VideoSink for DeferredVideoSink<K, F>
where
    K: VideoSink,
    F: FnMut() -> Result<K, SinkError> + Send,
{
    fn info(&self) -> SinkInfo {
        self.info.clone()
    }

    fn publish_frame(&mut self, frame: &VideoFrame) -> Result<(), SinkError> {
        let sink = if let Some(sink) = self.sink.take() {
            sink
        } else {
            info!(sink = %self.info.name, "opening the output device for the first frame");
            (self.open)()?
        };
        self.sink.insert(sink).publish_frame(frame)
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        Colormap, DepthMapConfig, Dimensions, EffectConfig, EffectRegistry, ModelId, Pipeline,
        PixelFormat, SinkInfo, StepOutcome,
        testing::{
            FakeClock, FakeDepthEstimator, FakeModelControl, FakeSourceFactory, SpyObserver,
            SpyVideoSink,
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
        model_control.register_constant("s", "Depth Pro 2 S", "S (24M)", 1.0);
        model_control.register_constant("b", "Depth Pro 2 B", "B (97M)", 4.0);

        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::DepthMap(DepthMapConfig {
                colormap: Colormap::Grayscale,
                min_depth_meters: Some(1.0),
                max_depth_meters: Some(4.0),
                invert: false,
            }),
            SourceInfo {
                name: "none".into(),
                description: "No source".into(),
            },
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )?;
        controller.set_source_factory(source_factory);
        model_control.set_sink(Arc::new(controller.clone()));
        controller.set_model_control(model_control);

        controller.switch_source(Some("cam0"))?;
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
            .preview_frame(2)?
            .expect("preview should exist after first frame");
        assert_eq!(preview1.dimensions, Dimensions::new(2, 1)?);
        assert_eq!(preview1.rgba, vec![255, 255, 255, 255, 255, 255, 255, 255]);

        controller.switch_source(Some("cam1"))?;
        controller.select_model(&ModelId::new("b"))?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        let preview2 = controller
            .preview_frame(2)?
            .expect("preview should update after second frame");
        assert_eq!(preview2.rgba, vec![0, 0, 0, 255, 0, 0, 0, 255]);
        assert_eq!(controller.status().source.name, "cam1");
        assert_eq!(controller.status().active_model, Some(ModelId::new("b")));
        Ok(())
    }

    fn passthrough_controller(
        frames_per_source: usize,
    ) -> Result<PipelineController, Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let frames = |seq_base: u64| -> Result<Vec<VideoFrame>, crate::FrameError> {
            (0..frames_per_source as u64)
                .map(|i| VideoFrame::packed(dims, PixelFormat::Rgb8, 0, seq_base + i, vec![0; 6]))
                .collect()
        };
        let source_factory = Arc::new(FakeSourceFactory::new());
        source_factory.register_frames("cam0", "Camera 0", frames(0)?);
        source_factory.register_frames("cam1", "Camera 1", frames(100)?);

        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SourceInfo {
                name: "none".into(),
                description: "No source".into(),
            },
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )?;
        controller.set_source_factory(source_factory);
        Ok(controller)
    }

    #[test]
    fn switching_source_restarts_frame_rate_measurement() -> Result<(), Box<dyn std::error::Error>>
    {
        let controller = passthrough_controller(2)?;
        let clock = FakeClock::with_step(Duration::from_millis(5));
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            clock.clone(),
            controller.clone(),
        );

        controller.switch_source(Some("cam0"))?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        controller.switch_source(Some("cam1"))?;
        clock.advance(Duration::from_secs(10));
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        // Each passthrough frame reads the clock twice, 5 ms apart, so the
        // first frame of a measurement reports 1000 / 5 = 200 FPS.
        assert_eq!(controller.status().current_fps, Some(200.0));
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
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            effect,
            SourceInfo {
                name: "none".into(),
                description: "No source".into(),
            },
            SinkInfo {
                name: "dp2".into(),
                description: "Depth".into(),
            },
        )?;
        controller.set_source_factory(source_factory);
        let model_control = Arc::new(FakeModelControl::new());
        model_control.register_constant("s", "Depth Pro 2 S", "S (24M)", 1.0);
        model_control.set_sink(Arc::new(controller.clone()));
        controller.set_model_control(model_control);
        controller.switch_source(Some("cam0"))?;
        Ok(controller)
    }

    fn grey_depth_map() -> EffectConfig {
        EffectConfig::DepthMap(DepthMapConfig {
            colormap: Colormap::Grayscale,
            min_depth_meters: Some(1.0),
            max_depth_meters: Some(4.0),
            invert: false,
        })
    }

    #[test]
    fn depth_effect_publishes_nothing_until_a_model_is_installed()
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

        let before = (pipeline.step()?, controller.status().output_effect);
        controller.select_model(&ModelId::new("s"))?;
        let after = (pipeline.step()?, controller.status().output_effect);

        let (_source, sink, _estimator) = pipeline.into_parts();
        assert_eq!(
            (before, after, sink.frames()),
            (
                (StepOutcome::Dropped, None),
                (StepOutcome::Processed, Some(grey_depth_map())),
                &[VideoFrame::packed(
                    dims,
                    PixelFormat::Rgb8,
                    0,
                    2,
                    vec![255; 6]
                )?][..],
            )
        );
        Ok(())
    }

    #[test]
    fn requested_depth_effect_waits_for_a_model_while_the_previous_effect_continues()
    -> Result<(), Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let first = VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 1, vec![9; 6])?;
        let second = VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 2, vec![9; 6])?;
        let controller =
            controller_without_model(EffectConfig::Passthrough, vec![first.clone(), second])?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            DynamicDepthEstimator::new(None, controller.clone()),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        controller.set_effect(grey_depth_map())?;
        let waiting = controller.status();
        pipeline.step()?;
        controller.select_model(&ModelId::new("s"))?;
        pipeline.step()?;

        let (_source, sink, _estimator) = pipeline.into_parts();
        assert_eq!(
            (
                waiting.active_effect,
                waiting.output_effect,
                controller.status().output_effect,
                sink.frames(),
            ),
            (
                grey_depth_map(),
                Some(EffectConfig::Passthrough),
                Some(grey_depth_map()),
                &[
                    first,
                    VideoFrame::packed(dims, PixelFormat::Rgb8, 0, 2, vec![255; 6])?
                ][..],
            )
        );
        Ok(())
    }

    #[test]
    fn selecting_the_source_being_read_keeps_it_open() -> Result<(), Box<dyn std::error::Error>> {
        let controller = passthrough_controller(2)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        controller.switch_source(Some("cam0"))?;
        let queued = controller.source_generation();
        controller.switch_source(Some("cam0"))?;
        let while_queued = controller.source_generation();
        pipeline.step()?;
        controller.switch_source(Some("cam0"))?;

        assert_eq!(
            (queued, while_queued, controller.source_generation()),
            (1, 1, 1)
        );
        Ok(())
    }

    #[test]
    fn idle_source_clears_frame_rate() -> Result<(), Box<dyn std::error::Error>> {
        let controller = passthrough_controller(1)?;
        controller.set_stay_alive_when_idle(true);
        let observer = Arc::new(SpyObserver::new());
        controller.set_observer(observer.clone());
        controller.switch_source(Some("cam0"))?;

        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("dp2", "Depth"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        let worker = std::thread::spawn(move || pipeline.run());

        let idle = observer.wait_for(Duration::from_secs(5), |status| {
            status.running && status.frames_processed == 1 && status.current_fps.is_none()
        });
        controller.request_shutdown();
        worker.join().expect("pipeline thread panicked")?;

        assert_matches!(idle, Some(_));
        assert_eq!(controller.status().current_fps, None);
        Ok(())
    }
}
