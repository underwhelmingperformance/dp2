// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::VecDeque,
    path::Path,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tracing::{debug, info, info_span, warn};

use crate::{
    ActiveModel, AsyncDepthEstimator, CaptureFormat, ChangeNotifier, ChangeSubscription, Clock,
    CompletedDepth, DepthError, DepthEstimator, DepthMap, Dimensions, EffectConfig,
    EffectDescriptor, EffectError, EffectRegistry, EstimatorSink, ExecutionProvider, FrameEffect,
    FrameError, FrameRate, IdleDelay, InputFrames, InputPreviewDemand, JobHandle, JobId,
    ModelControl, ModelControlError, ModelDescriptor, ModelId, ModelsSnapshot, MotionCompensation,
    OutputDevice, OutputPreviewDemand, OutputPreviewWatch, PipelineError, PreviewFrame,
    PreviewOutputFactory, PreviewStage, PreviewWidth, SinkError, SinkInfo, SourceError,
    SourceFactory, SourceInfo, SourceName, SourceStop, SourceTarget, Submission,
    VideoDeviceDescriptor, VideoFrame, VideoSink, VideoSource, downsample_preview,
    source_state::{LeaseTaken, Phase, Queued, SourceGeneration, SourceSlot, SourceStep, Start},
};

/// How often the status is published while only metrics change, so following
/// the status stream costs little while frames are processed.
const METRICS_INTERVAL: Duration = Duration::from_secs(1);

/// What the camera is doing. The pending change, such as a model being
/// loaded, is a model job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraState {
    /// The camera was stopped: the input source is released and the virtual
    /// camera is closed.
    Stopped,
    /// The camera is switched on and on standby, because nothing reads it: the
    /// input source is released, and the virtual camera stays open. The
    /// camera starts again when an application or a preview reads it.
    Standby,
    /// No source delivers frames: none is selected yet, the selected one is
    /// being opened, or it ended.
    WaitingForSource,
    /// Frames arrive, but the active effect needs a depth model and none is
    /// loaded yet, so the effect runs without a known depth.
    WaitingForModel,
    /// Processed frames are being published.
    Streaming,
    /// The pipeline loop has ended, so the camera cannot start again.
    Exited,
}

/// What the pipeline does when its source ends and nothing replaces it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndOfStream {
    /// The pipeline loop ends, and the camera reports
    /// [`CameraState::Exited`].
    #[default]
    Exit,
    /// The pipeline waits for another source, which a socket-activated
    /// daemon needs.
    WaitForSource,
}

/// A condition that can prevent camera discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraDiscoveryIssue {
    /// The user has no active local seat session and no cameras are visible.
    NoActiveSeat,
}

/// Snapshot of the pipeline's runtime configuration and metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStatus {
    /// What the camera is doing.
    pub state: CameraState,
    /// A condition that can explain an empty camera list.
    pub camera_discovery_issue: Option<CameraDiscoveryIssue>,
    /// The video source that the pipeline reads, or is about to read, once
    /// one has been selected and opened.
    pub source: Option<SourceInfo>,
    /// Output video sink metadata.
    pub sink: SinkInfo,
    /// The active frame effect configuration.
    pub active_effect: EffectConfig,
    /// The installed Depth Pro 2 model and its execution provider, once a
    /// model is installed.
    pub active_model: Option<ActiveModel>,
    /// Total frames successfully processed and published.
    pub frames_processed: u64,
    /// Total frames read and not published, because no effect could produce
    /// output, processing failed, or the camera stopped meanwhile.
    pub frames_dropped: u64,
    /// Smoothed output frame rate, measured between published frames.
    pub current_fps: Option<f64>,
    /// Smoothed rate at which the depth estimator finishes depth maps, in
    /// maps per second. The estimator runs at its own rate, so it can be
    /// lower than the output frame rate.
    pub depth_fps: Option<f64>,
    /// The nominal frame rate of the source, while frames arrive and once the
    /// source knows it.
    pub input_frame_rate: Option<FrameRate>,
    /// The format in which the source receives its frames, while frames
    /// arrive and once the source knows it.
    pub input_format: Option<CaptureFormat>,
    /// Most recent depth inference duration in milliseconds.
    pub last_inference_ms: Option<f64>,
    /// The age in milliseconds of the depth map for the most recent frame,
    /// from the submission of the map's frame to the submission of the most
    /// recent frame. The depth estimator runs at its own rate, so a frame can
    /// use a depth map from an earlier frame.
    pub depth_age_ms: Option<f64>,
    /// Most recent frame effect duration in milliseconds on the frame thread.
    /// For an effect on the GPU, this is the time to record and submit the GPU
    /// work, which finishes later.
    pub last_effect_ms: Option<f64>,
    /// Most recent focal length in pixels reported by the depth estimator.
    pub last_focal_length_px: Option<f32>,
    /// Dimensions of the most recently processed frame.
    pub frame_dimensions: Option<Dimensions>,
    /// Why the most recent frame was dropped, until a frame is published
    /// again. Depth estimation and effects can fail for a single frame, and
    /// the pipeline drops that frame and continues.
    pub frame_error: Option<String>,
    /// Why the most recent source failed, until a source delivers a frame
    /// again. A source fails when, for example, its camera is unplugged.
    pub source_error: Option<String>,
    /// Whether effects move each depth map to the frame that they apply it
    /// to, where they can.
    pub motion_compensation: bool,
    /// How long the camera publishes frames that nothing reads before the
    /// daemon puts it on standby.
    pub standby_after: IdleDelay,
    /// How long the depth model stays loaded while the camera publishes no
    /// frames.
    pub release_model_after: IdleDelay,
}

impl PipelineStatus {
    /// Forgets the source's frame rate and capture format, and returns
    /// whether the status had either.
    fn clear_input(&mut self) -> bool {
        let had_rate = self.input_frame_rate.take().is_some();
        self.input_format.take().is_some() || had_rate
    }
}

/// Receives notifications whenever the pipeline's observable status changes.
pub trait StateObserver: Send + Sync {
    /// Called with the updated [`PipelineStatus`] after effect swaps or
    /// lifecycle changes.
    fn on_status_changed(&self, status: &PipelineStatus);
}

/// An effect and the configuration that it was built from.
#[derive(Clone)]
struct BuiltEffect {
    config: EffectConfig,
    effect: Arc<dyn FrameEffect>,
}

/// Where the pipeline's depth maps come from.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DepthSupply {
    /// The pipeline's estimator is always ready.
    Fixed,
    /// A [`ModelControl`] installs models. The value is the active model,
    /// which is `None` until a model is selected or installed.
    Models(Option<ActiveModel>),
}

/// Whether the depth estimator's temporal state matches the frames that the
/// pipeline published.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthContinuity {
    /// Every published frame went through the estimator.
    Continuous,
    /// A frame was published without depth or dropped, or a reset was
    /// requested. The estimator resets before its next estimate.
    Stale,
}

/// The effect that was requested and the depth supply that decides whether
/// it can run.
struct OutputState {
    requested: BuiltEffect,
    depth: DepthSupply,
    /// An installed estimator that the pipeline loop has not yet taken.
    pending_estimator: Option<Box<dyn DepthEstimator>>,
}

impl OutputState {
    /// Whether `effect` can be requested: it needs no depth, or a model is
    /// active, which loads when a frame needs depth.
    fn accepts(&self, effect: &BuiltEffect) -> bool {
        !effect.effect.requires_depth() || self.depth != DepthSupply::Models(None)
    }

    /// Whether an estimator can give `effect` its depth.
    fn can_run(&self, effect: &BuiltEffect) -> bool {
        !effect.effect.requires_depth()
            || match &self.depth {
                DepthSupply::Fixed => true,
                DepthSupply::Models(model) => model.as_ref().is_some_and(ActiveModel::is_loaded),
            }
    }

    /// The requested effect once an estimator can give it depth. Until
    /// then the effect runs without a known depth: at start-up before the
    /// first model has loaded, and while a model is selected and no frame
    /// has needed it yet.
    fn output(&self) -> Option<&BuiltEffect> {
        self.can_run(&self.requested).then_some(&self.requested)
    }

    /// Copies the effect and the installed model into `status` and returns
    /// whether anything changed.
    fn publish(&self, status: &mut PipelineStatus) -> bool {
        let active_effect = self.requested.config.clone();
        let active_model = match &self.depth {
            DepthSupply::Models(model) => model.clone(),
            DepthSupply::Fixed => None,
        };
        let changed = status.active_effect != active_effect || status.active_model != active_model;
        status.active_effect = active_effect;
        status.active_model = active_model;
        changed
    }
}

/// The newest frame of one preview stage, and the notifier that wakes its
/// watchers when the frame changes.
#[derive(Default)]
struct PreviewSlot {
    latest: RwLock<Option<Arc<VideoFrame>>>,
    changes: ChangeNotifier,
}

impl PreviewSlot {
    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Option<Arc<VideoFrame>>> {
        self.latest
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn latest(&self, source: &SourceSlot) -> Option<Arc<VideoFrame>> {
        self.latest
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .filter(|frame| frame.source_generation() == Some(source.generation()))
            .cloned()
    }

    fn clear(&self) {
        if self.write().take().is_some() {
            self.changes.notify();
        }
    }

    fn clear_before(&self, generation: SourceGeneration) {
        let old = self.write().take_if(|frame| {
            frame
                .source_generation()
                .is_some_and(|source| source < generation)
        });
        if old.is_some() {
            self.changes.notify();
        }
    }
}

/// How the controller releases the camera's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Release {
    /// The user switched the camera off, so the virtual camera closes.
    Stop,
    /// Nothing reads the camera, so it goes on standby with the virtual
    /// camera open.
    Standby,
}

/// Keeps the input open while the camera is off, until it is dropped.
/// [`PipelineController::lease_input`] returns one.
#[must_use = "the input stays open only while the lease is kept"]
pub struct InputLease {
    controller: PipelineController,
}

impl Drop for InputLease {
    fn drop(&mut self) {
        self.controller.release_input_lease();
    }
}

struct ControllerInner {
    registry: EffectRegistry,
    output: Mutex<OutputState>,
    status: RwLock<PipelineStatus>,
    observer: Option<Arc<dyn StateObserver>>,
    source_factory: Option<Arc<dyn SourceFactory>>,
    // Start must wait for Stop to disable the device. Closing the device can
    // wait for the backend, so Stop drops the source lock before disabling it.
    output_device: Mutex<Option<Arc<dyn OutputDevice>>>,
    preview_output: Option<Arc<dyn PreviewOutputFactory>>,
    model_control: Option<Arc<dyn ModelControl>>,
    source: SourceSlot,
    input_preview: PreviewSlot,
    output_preview: PreviewSlot,
    output_demand: OutputPreviewDemand,
    motion_compensation: MotionCompensation,
    frame_epoch: AtomicU64,
    depth_continuity: Mutex<DepthContinuity>,
    status_changes: ChangeNotifier,
    /// When the metrics were last published.
    metrics_published: Mutex<Option<Duration>>,
}

/// Thread-safe handle shared between the video pipeline loop and external
/// control planes such as the Varlink service.
#[derive(Clone)]
pub struct PipelineController {
    inner: Arc<ControllerInner>,
}

/// Builds a [`PipelineController`] with the adapters that it uses. Without a
/// source factory, the controller cannot list, open, import or remove
/// sources. Without a model control, depth comes from the estimator that the
/// pipeline was built with.
#[must_use = "a builder does nothing until `build` is called"]
pub struct PipelineBuilder {
    registry: EffectRegistry,
    initial_effect: EffectConfig,
    sink: SinkInfo,
    source_factory: Option<Arc<dyn SourceFactory>>,
    output_device: Option<Arc<dyn OutputDevice>>,
    preview_output: Option<Arc<dyn PreviewOutputFactory>>,
    model_control: Option<Arc<dyn ModelControl>>,
    observer: Option<Arc<dyn StateObserver>>,
    end_of_stream: EndOfStream,
    shutdown: SourceStop,
    input_preview: InputPreviewDemand,
    output_preview: OutputPreviewDemand,
    motion_compensation: MotionCompensation,
    standby_after: IdleDelay,
    release_model_after: IdleDelay,
}

impl PipelineBuilder {
    /// Sets how long the camera publishes frames that nothing reads before
    /// the daemon puts it on standby. The controller only reports the
    /// delay: the daemon's task that follows the camera's readers acts on
    /// it. Without this call the delay is [`IdleDelay::Never`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, IdleDelay, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .standby_after(IdleDelay::from_seconds(Some(10)))
    /// .build()?;
    ///
    /// assert_eq!(controller.status().standby_after.seconds(), Some(10));
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub const fn standby_after(mut self, delay: IdleDelay) -> Self {
        self.standby_after = delay;
        self
    }

    /// Sets how long the depth model stays loaded while the camera
    /// publishes no frames. The controller only reports the delay, as with
    /// [`PipelineBuilder::standby_after`]. Without this call the delay is
    /// [`IdleDelay::Never`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, IdleDelay, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .release_model_after(IdleDelay::from_seconds(Some(300)))
    /// .build()?;
    ///
    /// assert_eq!(controller.status().release_model_after.seconds(), Some(300));
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub const fn release_model_after(mut self, delay: IdleDelay) -> Self {
        self.release_model_after = delay;
        self
    }

    /// Uses `setting` as the controller's motion compensation setting, which
    /// the caller also gives to the effects that move depth maps. Without
    /// one, the setting starts off.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, MotionCompensation, PipelineController, SinkInfo,
    /// };
    ///
    /// let setting = MotionCompensation::new(true);
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .motion_compensation(setting.clone())
    /// .build()?;
    ///
    /// controller.set_motion_compensation(false);
    /// assert!(!setting.is_on());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn motion_compensation(mut self, setting: MotionCompensation) -> Self {
        self.motion_compensation = setting;
        self
    }

    /// Counts the watchers of the output preview in `demand`, which the
    /// caller also gives to whatever makes preview thumbnails of the output
    /// frames.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, OutputPreviewDemand, PipelineController, SinkInfo,
    /// };
    ///
    /// let demand = OutputPreviewDemand::default();
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .output_preview_demand(demand.clone())
    /// .build()?;
    /// let watch = controller.watch_output_preview();
    /// assert!(demand.is_watched());
    /// drop(watch);
    /// assert!(!demand.is_watched());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn output_preview_demand(mut self, demand: OutputPreviewDemand) -> Self {
        self.output_preview = demand;
        self
    }

    /// Returns the input preview demand for the frame importer. The controller
    /// updates it as viewers take and release input preview leases.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let builder = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// );
    /// let demand = builder.input_preview_demand();
    /// let controller = builder.build()?;
    /// let lease = controller.lease_input()?;
    /// assert!(demand.is_watched());
    /// drop(lease);
    /// assert!(!demand.is_watched());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn input_preview_demand(&self) -> InputPreviewDemand {
        self.input_preview.clone()
    }

    /// Uses `factory` to discover, open, import and remove video sources.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, testing::FakeSourceFactory,
    /// };
    ///
    /// let factory = Arc::new(FakeSourceFactory::new());
    /// factory.register_empty("cam0", "Camera");
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .sources(factory)
    /// .build()?;
    /// assert_eq!(controller.list_sources()?.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sources(mut self, factory: Arc<dyn SourceFactory>) -> Self {
        self.source_factory = Some(factory);
        self
    }

    /// Opens and closes the virtual camera through `device` when the camera
    /// starts and stops.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DeferredVideoSink, EffectConfig, EffectRegistry, PipelineController, SinkInfo,
    ///     testing::SpyVideoSink,
    /// };
    ///
    /// let info = SinkInfo {
    ///     name: "out".into(),
    ///     description: "Out".into(),
    /// };
    /// let sink = DeferredVideoSink::new(info.clone(), || Ok(SpyVideoSink::new("out", "Out")));
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     info,
    /// )
    /// .output_device(sink.device())
    /// .build()?;
    /// controller.stop();
    /// assert!(controller.is_stopped());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn output_device(mut self, device: Arc<dyn OutputDevice>) -> Self {
        self.output_device = Some(device);
        self
    }

    /// Uses `factory` to publish preview video streams.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{PipelineBuilder, PreviewOutputFactory};
    /// fn configure(
    ///     builder: PipelineBuilder,
    ///     factory: Arc<dyn PreviewOutputFactory>,
    /// ) -> PipelineBuilder {
    ///     builder.preview_output(factory)
    /// }
    /// ```
    pub fn preview_output(mut self, factory: Arc<dyn PreviewOutputFactory>) -> Self {
        self.preview_output = Some(factory);
        self
    }

    /// Takes depth from the models that `control` installs and passes model
    /// requests to it. An effect that requires depth produces no output until
    /// the first model is installed.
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
    /// let control = Arc::new(FakeModelControl::new());
    /// control.register_constant("s", "Small", "24M", 1.0);
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(control)
    /// .build()?;
    /// assert_eq!(controller.list_models().len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn models(mut self, control: Arc<dyn ModelControl>) -> Self {
        self.model_control = Some(control);
        self
    }

    /// Reports every status change to `observer`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, testing::SpyObserver,
    /// };
    ///
    /// let observer = Arc::new(SpyObserver::new());
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .observer(observer.clone())
    /// .build()?;
    /// controller.stop();
    /// assert!(!observer.snapshots().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn observer(mut self, observer: Arc<dyn StateObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Sets what [`crate::DynamicVideoSource`] does when the current source
    /// ends and nothing replaces it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, EndOfStream, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .end_of_stream(EndOfStream::WaitForSource)
    /// .build()?;
    /// assert_eq!(controller.end_of_stream(), EndOfStream::WaitForSource);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub const fn end_of_stream(mut self, end_of_stream: EndOfStream) -> Self {
        self.end_of_stream = end_of_stream;
        self
    }

    /// Uses a shared stop signal for daemon shutdown.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceStop};
    ///
    /// let stop = SourceStop::new();
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .with_shutdown(stop.clone())
    /// .build()?;
    /// controller.request_shutdown();
    /// assert!(stop.is_requested());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn with_shutdown(mut self, shutdown: SourceStop) -> Self {
        self.shutdown = shutdown;
        self
    }

    /// Builds the controller and validates the initial effect.
    ///
    /// # Errors
    ///
    /// Returns an [`EffectError`] if the registry cannot build the initial
    /// effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .build()?;
    /// assert_eq!(controller.active_effect(), EffectConfig::Passthrough);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn build(self) -> Result<PipelineController, EffectError> {
        let initial = BuiltEffect {
            effect: Arc::from(self.registry.build(&self.initial_effect)?),
            config: self.initial_effect.clone(),
        };
        let status = PipelineStatus {
            state: CameraState::WaitingForSource,
            camera_discovery_issue: None,
            source: None,
            sink: self.sink,
            active_effect: self.initial_effect,
            active_model: None,
            frames_processed: 0,
            frames_dropped: 0,
            current_fps: None,
            depth_fps: None,
            input_frame_rate: None,
            input_format: None,
            last_inference_ms: None,
            depth_age_ms: None,
            last_effect_ms: None,
            last_focal_length_px: None,
            frame_dimensions: None,
            frame_error: None,
            source_error: None,
            motion_compensation: self.motion_compensation.is_on(),
            standby_after: self.standby_after,
            release_model_after: self.release_model_after,
        };
        let depth = if self.model_control.is_some() {
            DepthSupply::Models(None)
        } else {
            DepthSupply::Fixed
        };
        let source = SourceSlot::new(self.shutdown, self.input_preview);
        source.set_end_of_stream(self.end_of_stream);
        let output = OutputState {
            requested: initial,
            depth,
            pending_estimator: None,
        };

        Ok(PipelineController {
            inner: Arc::new(ControllerInner {
                registry: self.registry,
                output: Mutex::new(output),
                status: RwLock::new(status),
                observer: self.observer,
                source_factory: self.source_factory,
                output_device: Mutex::new(self.output_device),
                preview_output: self.preview_output,
                model_control: self.model_control,
                source,
                input_preview: PreviewSlot::default(),
                output_preview: PreviewSlot::default(),
                output_demand: self.output_preview,
                motion_compensation: self.motion_compensation,
                frame_epoch: AtomicU64::new(0),
                depth_continuity: Mutex::new(DepthContinuity::Continuous),
                status_changes: ChangeNotifier::new(),
                metrics_published: Mutex::new(None),
            }),
        })
    }
}

impl PipelineController {
    /// Starts building a controller with `registry`, `initial_effect` and the
    /// virtual camera described by `sink`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "dp2".into(),
    ///         description: "Depth".into(),
    ///     },
    /// )
    /// .build()?;
    /// assert_eq!(controller.status().sink.name, "dp2");
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn builder(
        registry: EffectRegistry,
        initial_effect: EffectConfig,
        sink: SinkInfo,
    ) -> PipelineBuilder {
        PipelineBuilder {
            registry,
            initial_effect,
            sink,
            source_factory: None,
            output_device: None,
            preview_output: None,
            model_control: None,
            observer: None,
            end_of_stream: EndOfStream::Exit,
            shutdown: SourceStop::new(),
            input_preview: InputPreviewDemand::default(),
            output_preview: OutputPreviewDemand::default(),
            motion_compensation: MotionCompensation::new(false),
            standby_after: IdleDelay::Never,
            release_model_after: IdleDelay::Never,
        }
    }

    /// Creates a controller with `registry` and validates `initial_effect`,
    /// without sources, models or an output device. It is
    /// [`PipelineController::builder`] followed by [`PipelineBuilder::build`].
    ///
    /// # Errors
    ///
    /// Returns an [`EffectError`] if `initial_effect` cannot be constructed by
    /// `registry`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "dp2".into(),
    ///         description: "Depth".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.active_effect(), EffectConfig::default());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn new(
        registry: EffectRegistry,
        initial_effect: EffectConfig,
        sink: SinkInfo,
    ) -> Result<Self, EffectError> {
        Self::builder(registry, initial_effect, sink).build()
    }

    /// Returns what the pipeline does when its source ends and nothing
    /// replaces it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, EndOfStream, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.end_of_stream(), EndOfStream::Exit);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn end_of_stream(&self) -> EndOfStream {
        self.inner.source.end_of_stream()
    }

    /// Returns the source generation, which only increases. The controller
    /// increases it when it queues an opened source and when the camera
    /// stops.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.source_generation(), 0);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn source_generation(&self) -> u64 {
        self.inner.source.generation().get()
    }

    pub(crate) fn current_source_generation(&self) -> SourceGeneration {
        self.inner.source.generation()
    }

    /// Lists available PipeWire video devices and imported looping videos.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if device discovery fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(controller.list_sources()?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError> {
        match &self.inner.source_factory {
            Some(factory) => factory.list_sources(),
            None => Ok(Vec::new()),
        }
    }

    /// Returns a subscription that wakes when a source appears or
    /// disappears. Without a [`SourceFactory`] the list never changes, and
    /// neither does the subscription.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, testing::FakeSourceFactory,
    /// };
    ///
    /// let factory = Arc::new(FakeSourceFactory::new());
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .sources(factory.clone())
    /// .build()?;
    /// let mut changes = controller.subscribe_sources();
    /// factory.register_empty("cam0", "Camera");
    /// # futures_executor::block_on(async {
    /// changes.changed().await;
    /// # });
    /// assert_eq!(controller.list_sources()?.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn subscribe_sources(&self) -> ChangeSubscription {
        self.source_factory().map_or_else(
            |_| ChangeNotifier::new().subscribe(),
            |factory| factory.subscribe(),
        )
    }

    /// Opens a replacement video source via the configured [`SourceFactory`]
    /// and queues it for immediate activation in the pipeline loop. When
    /// `target` is the source that the pipeline is reading from or is about to
    /// switch to, this returns that source and leaves it open. While the
    /// camera is stopped, this records `target` without opening it, and
    /// [`PipelineController::start`] opens it.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if no [`SourceFactory`] is attached or if
    /// opening `target` fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceName, SourceTarget,
    ///     testing::FakeSourceFactory,
    /// };
    ///
    /// let factory = Arc::new(FakeSourceFactory::new());
    /// factory.register_empty("cam1", "Second Camera");
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .sources(factory)
    /// .build()?;
    /// let info = controller
    ///     .switch_source(&SourceTarget::named("cam1").expect("a test source has a name"))?;
    /// assert_eq!(
    ///     info.name,
    ///     SourceName::new("cam1").expect("a test source has a name")
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn switch_source(&self, target: &SourceTarget) -> Result<SourceInfo, SourceError> {
        let factory = self.source_factory()?;

        if let Some(name) = target.name()
            && self.inner.source.is_reading(name)
            && let Some(source) = self.status().source
        {
            debug!(source = %name, "video source is already selected");
            return Ok(source);
        }

        if !self.inner.source.is_input_open() {
            let info = describe_source(factory.as_ref(), target)?;
            self.inner.source.select(info.name.clone());
            self.show_source(&info);
            info!(source = %info.name, "recorded the video source to open when the camera starts");
            return Ok(info);
        }

        let (source, generation) = self.open_source(factory.as_ref(), target)?;
        let info = source.info().ok_or(SourceError::MissingMetadata)?;
        match self
            .inner
            .source
            .queue(source, generation, info.name.clone())
        {
            Queued::Accepted { replaced } => {
                drop(replaced);
                self.inner.input_preview.clear_before(generation);
                self.inner.output_preview.clear_before(generation);
                self.show_source(&info);
                info!(source = %info.name, "queued runtime video source switch");
            }
            Queued::Stopped(source) => {
                drop(source);
                self.show_source(&info);
                info!(
                    source = %info.name,
                    "the camera stopped while the video source opened, so it opens when the camera starts"
                );
            }
            Queued::Superseded(source) => {
                drop(source);
                debug!(source = %info.name, "a newer video source request replaced this one");
            }
        }
        Ok(info)
    }

    /// Opens the selected source again when it ended while the camera was on,
    /// as when its camera was unplugged, and the factory lists it again.
    /// Returns the source when it opened it, and `None` when no source was
    /// lost or the lost source is still missing. The daemon calls this
    /// whenever the list of sources changes.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if no [`SourceFactory`] is attached, the
    /// sources cannot be listed, or the source fails to open.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, testing::FakeSourceFactory,
    /// };
    ///
    /// let factory = Arc::new(FakeSourceFactory::new());
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .sources(factory)
    /// .build()?;
    /// assert_eq!(controller.reopen_lost_source()?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reopen_lost_source(&self) -> Result<Option<SourceInfo>, SourceError> {
        let Some(name) = self.inner.source.lost() else {
            return Ok(None);
        };
        let listed = self
            .source_factory()?
            .list_sources()?
            .iter()
            .any(|source| source.name == name);
        if !listed {
            return Ok(None);
        }
        info!(source = %name, "the lost video source is back, so it opens again");
        self.switch_source(&SourceTarget::Named(name)).map(Some)
    }

    fn source_factory(&self) -> Result<Arc<dyn SourceFactory>, SourceError> {
        self.inner
            .source_factory
            .clone()
            .ok_or(SourceError::NotConfigured)
    }

    /// Opens `target` and returns it with the generation that it gets when it
    /// is queued. The current source keeps running until then, so a source
    /// that fails to open leaves it in place.
    fn open_source(
        &self,
        factory: &dyn SourceFactory,
        target: &SourceTarget,
    ) -> Result<(Box<dyn VideoSource>, SourceGeneration), SourceError> {
        let (generation, stop) = self.inner.source.reserve();
        Ok((factory.open_source(target, stop)?, generation))
    }

    /// Publishes `info` as the source in the status.
    fn show_source(&self, info: &SourceInfo) {
        self.update_status(|status| status.source.replace(info.clone()).as_ref() != Some(info));
    }

    /// Imports a video file as a looping PipeWire source device and optionally
    /// switches the pipeline to it.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if no [`SourceFactory`] is attached, importing
    /// fails, or switching to the imported device fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceKind,
    ///     testing::FakeSourceFactory,
    /// };
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .sources(Arc::new(FakeSourceFactory::new()))
    /// .build()?;
    /// let device = controller.import_video(Path::new("/tmp/sample.webm"), true)?;
    /// assert!(matches!(device.kind, SourceKind::ImportedVideo { .. }));
    /// assert_eq!(
    ///     controller.status().source.map(|source| source.name),
    ///     Some(device.name)
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn import_video(
        &self,
        path: &Path,
        select: bool,
    ) -> Result<VideoDeviceDescriptor, SourceError> {
        let factory = self.source_factory()?;

        let device = factory.import_video(path)?;
        if select {
            let _ = self.switch_source(&SourceTarget::Named(device.name.clone()))?;
        }
        Ok(device)
    }

    /// Stops and removes a previously imported looping video device.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if no [`SourceFactory`] is attached or the
    /// device does not exist.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, testing::FakeSourceFactory,
    /// };
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .sources(Arc::new(FakeSourceFactory::new()))
    /// .build()?;
    /// let device = controller.import_video(Path::new("/tmp/sample.webm"), false)?;
    /// controller.remove_video(&device.name)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn remove_video(&self, name: &SourceName) -> Result<(), SourceError> {
        let factory = self.source_factory()?;
        factory.remove_video(name)
    }

    /// Returns the selectable models and the model jobs, or an empty snapshot
    /// when no [`ModelControl`] is attached.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, ModelsSnapshot, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.models_snapshot(), ModelsSnapshot::default());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn models_snapshot(&self) -> ModelsSnapshot {
        self.model_control()
            .map_or_else(|_| ModelsSnapshot::default(), |control| control.snapshot())
    }

    /// Returns a subscription that wakes whenever
    /// [`PipelineController::models_snapshot`] may have changed. Without a
    /// [`ModelControl`] the snapshot never changes, and neither does the
    /// subscription.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let _changes = controller.subscribe_models();
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn subscribe_models(&self) -> ChangeSubscription {
        self.model_control().map_or_else(
            |_| ChangeNotifier::new().subscribe(),
            |control| control.subscribe(),
        )
    }

    /// Lists the selectable Depth Pro 2 models.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(controller.list_models().is_empty());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        self.models_snapshot().models
    }

    /// Queues a job that makes `id` the active model and returns the job. The
    /// model is downloaded first if it is not on disk.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached or it
    /// rejects the request.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     ActiveModel, EffectConfig, EffectRegistry, ExecutionProvider, JobEnd, JobPhase, ModelId,
    ///     PipelineController, SinkInfo, testing::FakeModelControl,
    /// };
    ///
    /// let control = Arc::new(FakeModelControl::new());
    /// control.register_constant("b", "Depth Pro 2 B", "97M", 3.0);
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(control.clone())
    /// .build()?;
    /// control.set_sink(Arc::new(controller.clone()));
    ///
    /// let queued = controller.select_model(&ModelId::new("b"))?;
    /// assert_eq!(queued.job.phase, JobPhase::Finished(JobEnd::Done));
    /// assert_eq!(
    ///     controller.status().active_model,
    ///     Some(ActiveModel {
    ///         id: ModelId::new("b"),
    ///         execution_provider: Some(ExecutionProvider::Cpu),
    ///     })
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn select_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        self.model_control()?.select_model(id)
    }

    /// Makes `id` the active model without loading it, when its files are
    /// already local, and returns `None`. The model loads when a frame first
    /// needs depth, and until it has loaded the status reports no execution
    /// provider for it. A model that has to be downloaded first is selected
    /// as [`PipelineController::select_model`] does, and the method returns
    /// that job.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`PipelineController::select_model`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     ActiveModel, EffectConfig, EffectRegistry, ModelId, PipelineController, SinkInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let models = Arc::new(FakeModelControl::new());
    /// models.register_constant("s", "Small", "1 MB", 2.0);
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(models)
    /// .build()?;
    ///
    /// assert!(
    ///     controller
    ///         .select_model_on_demand(&ModelId::new("s"))?
    ///         .is_none()
    /// );
    /// assert_eq!(
    ///     controller.status().active_model,
    ///     Some(ActiveModel {
    ///         id: ModelId::new("s"),
    ///         execution_provider: None,
    ///     })
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn select_model_on_demand(
        &self,
        id: &ModelId,
    ) -> Result<Option<JobHandle>, ModelControlError> {
        let job = self.model_control()?.select_model_on_demand(id)?;
        if job.is_none() {
            self.set_selected_model(Some(id.clone()));
        }
        Ok(job)
    }

    /// Asks for the selected model to load, because a frame of `frames`
    /// needs depth and no estimator is installed.
    fn load_selected_model(&self, frames: Dimensions) {
        if let Some(models) = &self.inner.model_control {
            models.load_selected(frames);
        }
    }

    /// Queues a job that downloads `id` without changing the active model,
    /// and returns the job. See [`ModelControl::download_model`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached or it
    /// rejects the request.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, JobEnd, JobPhase, ModelId, PipelineController, SinkInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let control = Arc::new(FakeModelControl::new());
    /// control.register_constant("b", "Depth Pro 2 B", "97M", 3.0);
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(control)
    /// .build()?;
    ///
    /// let downloaded = controller.download_model(&ModelId::new("b"))?;
    /// assert_eq!(downloaded.job.phase, JobPhase::Finished(JobEnd::Done));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn download_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        self.model_control()?.download_model(id)
    }

    /// Queues a job that refreshes every cached model and returns the job.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached or it
    /// cannot refresh models.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, ModelControlError, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(
    ///     controller.refresh_models().map(|queued| queued.job),
    ///     Err(ModelControlError::NotConfigured)
    /// );
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn refresh_models(&self) -> Result<JobHandle, ModelControlError> {
        self.model_control()?.refresh_models()
    }

    /// Removes the downloaded copy of model `id` from the model cache.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached or
    /// the model cannot be removed.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, ModelControlError, ModelId, PipelineController, SinkInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(Arc::new(FakeModelControl::new()))
    /// .build()?;
    /// assert_eq!(
    ///     controller.remove_model(&ModelId::new("x")),
    ///     Err(ModelControlError::UnknownModel(ModelId::new("x")))
    /// );
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn remove_model(&self, id: &ModelId) -> Result<(), ModelControlError> {
        self.model_control()?.remove_model(id)
    }

    /// Allows or forbids model downloads and saves the choice.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached,
    /// downloads are locked off, or the choice cannot be saved.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     DownloadPolicy, EffectConfig, EffectRegistry, PipelineController, SinkInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(Arc::new(FakeModelControl::new()))
    /// .build()?;
    /// controller.set_downloads_allowed(false)?;
    /// assert_eq!(controller.models_snapshot().downloads, DownloadPolicy::Off);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_downloads_allowed(&self, allowed: bool) -> Result<(), ModelControlError> {
        self.model_control()?.set_downloads_allowed(allowed)
    }

    /// Returns the current state of the unfinished model job `id` with a
    /// subscription to its later states.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached or no
    /// unfinished job has `id`.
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
    /// let control = Arc::new(FakeModelControl::new());
    /// control.set_manual(true);
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(control)
    /// .build()?;
    ///
    /// let queued = controller.refresh_models()?;
    /// let watched = controller.watch_model_job(queued.job.id)?;
    /// assert_eq!(watched.job, queued.job);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn watch_model_job(&self, id: JobId) -> Result<JobHandle, ModelControlError> {
        self.model_control()?.watch_job(id)
    }

    /// Cancels the unfinished model job `id`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if no [`ModelControl`] is attached or no
    /// unfinished job has `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, JobId, ModelControlError, PipelineController, SinkInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(Arc::new(FakeModelControl::new()))
    /// .build()?;
    /// assert_eq!(
    ///     controller.cancel_model_job(JobId::from(7)),
    ///     Err(ModelControlError::NoSuchJob(JobId::from(7)))
    /// );
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn cancel_model_job(&self, id: JobId) -> Result<(), ModelControlError> {
        self.model_control()?.cancel_job(id)
    }

    fn model_control(&self) -> Result<Arc<dyn ModelControl>, ModelControlError> {
        self.inner
            .model_control
            .clone()
            .ok_or(ModelControlError::NotConfigured)
    }

    /// Returns a downsampled RGBA8 [`PreviewFrame`] of the newest frame of
    /// `stage`, or `Ok(None)` when there is none. The output has a frame once
    /// one is published, and the input once one arrives while the input is
    /// open.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError`] if `max_width` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, PreviewStage, PreviewWidth, SinkInfo,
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
    /// assert_eq!(
    ///     controller.preview_frame(PreviewStage::Output, PreviewWidth::DEFAULT)?,
    ///     None
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn preview_frame(
        &self,
        stage: PreviewStage,
        max_width: PreviewWidth,
    ) -> Result<Option<PreviewFrame>, FrameError> {
        let Some(frame) = self.preview_source_frame(stage) else {
            return Ok(None);
        };
        let preview = downsample_preview(&frame, max_width);
        if frame.source_generation() != Some(self.current_source_generation()) {
            return Ok(None);
        }
        preview.map(Some)
    }

    /// Returns the latest frame of `stage`, which may reside on the GPU.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, PreviewStage, SinkInfo};
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Output".into(),
    ///     },
    /// )?;
    /// assert!(
    ///     controller
    ///         .preview_source_frame(PreviewStage::Input)
    ///         .is_none()
    /// );
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn preview_source_frame(&self, stage: PreviewStage) -> Option<Arc<VideoFrame>> {
        self.preview(stage).latest(&self.inner.source)
    }

    /// Returns the stream factory, if the daemon configured one.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::PipelineController;
    /// fn supports_stream_previews(controller: &PipelineController) -> bool {
    ///     controller.preview_output().is_some()
    /// }
    /// ```
    #[must_use]
    pub fn preview_output(&self) -> Option<&dyn PreviewOutputFactory> {
        self.inner.preview_output.as_deref()
    }

    /// Returns a snapshot of the current pipeline status.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.status().frames_processed, 0);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn status(&self) -> PipelineStatus {
        self.inner
            .status
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Reports a change in the camera discovery issue.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     CameraDiscoveryIssue, EffectConfig, EffectRegistry, PipelineController, SinkInfo,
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
    /// let issue = Some(CameraDiscoveryIssue::NoActiveSeat);
    /// controller.set_camera_discovery_issue(issue);
    /// assert_eq!(controller.status().camera_discovery_issue, issue);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_camera_discovery_issue(&self, issue: Option<CameraDiscoveryIssue>) {
        self.update_status(|status| {
            std::mem::replace(&mut status.camera_discovery_issue, issue) != issue
        });
    }

    /// Turns motion compensation on or off for the frames after this call,
    /// and reports the setting in the status.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let mut changes = controller.subscribe_status();
    /// controller.set_motion_compensation(true);
    /// futures_executor::block_on(changes.changed());
    /// assert!(controller.status().motion_compensation);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_motion_compensation(&self, on: bool) {
        self.inner.motion_compensation.set(on);
        self.update_status(|status| std::mem::replace(&mut status.motion_compensation, on) != on);
    }

    /// Changes how long the camera publishes frames that nothing reads
    /// before the daemon puts it on standby. The status reports the delay,
    /// and the daemon applies it at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, IdleDelay, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let mut changes = controller.subscribe_status();
    /// controller.set_standby_after(IdleDelay::from_seconds(Some(60)));
    /// futures_executor::block_on(changes.changed());
    /// assert_eq!(controller.status().standby_after.seconds(), Some(60));
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_standby_after(&self, delay: IdleDelay) {
        self.update_status(|status| std::mem::replace(&mut status.standby_after, delay) != delay);
    }

    /// Changes how long the depth model stays loaded while the camera
    /// publishes no frames. The status reports the delay, and the daemon
    /// applies it at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, IdleDelay, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_release_model_after(IdleDelay::Never);
    /// assert_eq!(controller.status().release_model_after, IdleDelay::Never);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_release_model_after(&self, delay: IdleDelay) {
        self.update_status(|status| {
            std::mem::replace(&mut status.release_model_after, delay) != delay
        });
    }

    /// Lists all effects registered in the pipeline's [`EffectRegistry`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.list_effects().len(), 11);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn list_effects(&self) -> Vec<EffectDescriptor> {
        self.inner.registry.descriptors()
    }

    /// Returns the currently active [`EffectConfig`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.active_effect(), EffectConfig::Passthrough);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn active_effect(&self) -> EffectConfig {
        lock(&self.inner.output).requested.config.clone()
    }

    /// Validates `config` and makes it the requested frame effect.
    ///
    /// The pipeline cuts over to the new effect between two frames.
    /// Requesting the effect that is already requested changes nothing.
    ///
    /// # Errors
    ///
    /// Returns an [`EffectError`] if `config` is unknown or invalid, or
    /// [`EffectError::ModelRequired`] if the effect needs depth and no depth
    /// model is installed. The previous effect remains requested.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let applied = controller.set_effect(EffectConfig::Passthrough)?;
    /// assert_eq!(applied, EffectConfig::Passthrough);
    /// assert_eq!(controller.active_effect(), EffectConfig::Passthrough);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_effect(&self, config: EffectConfig) -> Result<EffectConfig, EffectError> {
        if self.active_effect() == config {
            debug!(effect = %config.id(), "effect is already requested");
            return Ok(config);
        }

        let built = BuiltEffect {
            effect: Arc::from(self.inner.registry.build(&config)?),
            config: config.clone(),
        };
        if !lock(&self.inner.output).accepts(&built) {
            return Err(EffectError::ModelRequired(config.id()));
        }
        self.change_output(|state| state.requested = built);
        info!(effect = %config.id(), "requested effect");
        Ok(config)
    }

    /// Requests that the depth estimator discard its temporal streaming state
    /// before the next inference call.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.request_depth_reset();
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn request_depth_reset(&self) {
        self.mark_depth_stale();
    }

    /// Stops the camera: the pipeline releases the input source, the virtual
    /// camera is closed, and the preview is cleared. The effect, the model and
    /// the selected source are kept for [`PipelineController::start`].
    /// Stopping a stopped camera changes nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.stop();
    /// assert_eq!(controller.status().state, dp2_core::CameraState::Stopped);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn stop(&self) {
        self.release(Release::Stop);
    }

    /// Puts the camera on standby while nothing reads it: the pipeline releases
    /// the input source as [`PipelineController::stop`] does, and the virtual
    /// camera stays open, so applications still list it. The camera's state
    /// becomes [`CameraState::Standby`] until [`PipelineController::wake`] or
    /// [`PipelineController::start`]. A camera that is stopped or already
    /// is on standby stays as it is.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CameraState, EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.stand_by();
    /// assert_eq!(controller.status().state, CameraState::Standby);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn stand_by(&self) {
        self.release(Release::Standby);
    }

    /// Starts a camera on standby again, as [`PipelineController::start`]
    /// does. A camera in any other state stays as it is, so this never starts a
    /// camera that was stopped.
    ///
    /// # Errors
    ///
    /// Returns a [`SourceError`] if the selected source cannot be opened. The
    /// camera then stays on standby.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CameraState, EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.stop();
    /// controller.wake()?;
    /// assert_eq!(controller.status().state, CameraState::Stopped);
    ///
    /// controller.start()?;
    /// controller.stand_by();
    /// controller.wake()?;
    /// assert_eq!(controller.status().state, CameraState::WaitingForSource);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn wake(&self) -> Result<(), SourceError> {
        if !self.inner.source.is_on_standby() {
            return Ok(());
        }
        self.begin(Start::Wake)
    }

    fn release(&self, release: Release) {
        let (input_open, stopped) = {
            let device = lock(&self.inner.output_device);
            let (stopped, queued) = match release {
                Release::Stop => self.inner.source.stop(),
                Release::Standby => self.inner.source.stand_by(),
            };
            drop(queued);
            let Some(stopped) = stopped else {
                return;
            };
            if let Some(device) = device.as_deref() {
                match release {
                    Release::Stop => device.disable(),
                    Release::Standby => device.stand_by(),
                }
            }
            self.inner.output_preview.clear();
            let input_open = self.inner.source.is_input_open();
            if !input_open {
                self.inner.input_preview.clear();
            }
            (input_open, stopped)
        };
        self.update_status(|status| {
            status.current_fps = None;
            status.depth_fps = None;
            if !input_open {
                status.clear_input();
            }
            true
        });
        stopped.publish(|| self.publish_state());
        match release {
            Release::Stop => info!(input_open, "stopped the camera"),
            Release::Standby => info!(
                input_open,
                "the camera is on standby, because nothing reads it"
            ),
        }
    }

    /// Takes a lease that keeps the input open while the camera is off, so
    /// the input preview keeps changing. If the camera is off and its input
    /// is closed, the selected source opens now. The input closes when the
    /// last lease is dropped while the camera is off.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the selected source cannot be opened.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let lease = controller.lease_input()?;
    /// controller.stop();
    /// drop(lease);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lease_input(&self) -> Result<InputLease, SourceError> {
        let lease = InputLease {
            controller: self.clone(),
        };
        let LeaseTaken::InputClosed {
            selected: Some(name),
        } = self.inner.source.lease()
        else {
            return Ok(lease);
        };
        let factory = self.source_factory()?;
        let (source, generation) =
            self.open_source(factory.as_ref(), &SourceTarget::Named(name))?;
        let info = source.info().ok_or(SourceError::MissingMetadata)?;
        if let Some(unused) = self.inner.source.preview(source, generation) {
            drop(unused);
            return Ok(lease);
        }
        self.show_source(&info);
        self.publish_state();
        info!(source = %info.name, "opened the input for a preview while the camera is off");
        Ok(lease)
    }

    fn release_input_lease(&self) {
        let (closed, queued) = self.inner.source.unlease();
        drop(queued);
        if !closed {
            return;
        }
        self.inner.input_preview.clear();
        self.update_status(PipelineStatus::clear_input);
        self.publish_state();
        info!("closed the input after the last preview ended");
    }

    /// Returns a subscription that wakes whenever the newest frame of `stage`
    /// changes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, PreviewStage, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let _changes = controller.subscribe_preview(PreviewStage::Input);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn subscribe_preview(&self, stage: PreviewStage) -> ChangeSubscription {
        self.preview(stage).changes.subscribe()
    }

    /// Starts watching the output preview, so the effects make a preview
    /// thumbnail of each output frame. The watch lasts until the returned
    /// value is dropped. A caller that follows the output preview keeps a
    /// watch for as long as it follows.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let _watch = controller.watch_output_preview();
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use = "the watch ends when the value is dropped"]
    pub fn watch_output_preview(&self) -> OutputPreviewWatch {
        self.inner.output_demand.watch()
    }

    fn preview(&self, stage: PreviewStage) -> &PreviewSlot {
        match stage {
            PreviewStage::Input => &self.inner.input_preview,
            PreviewStage::Output => &self.inner.output_preview,
        }
    }

    fn record_input(&self, frame: Arc<VideoFrame>, generation: SourceGeneration) -> bool {
        let preview = &self.inner.input_preview;
        if self
            .inner
            .source
            .with_current_input(generation, || *preview.write() = Some(frame))
            .is_none()
        {
            return false;
        }
        preview.changes.notify();
        true
    }

    fn publish_output(
        &self,
        sink: &mut impl VideoSink,
        frame: VideoFrame,
        generation: SourceGeneration,
    ) -> Result<bool, SinkError> {
        let preview = &self.inner.output_preview;
        let Some(result) = self.inner.source.with_current_output(generation, || {
            sink.publish_frame(&frame)?;
            *preview.write() = Some(Arc::new(frame.with_source_generation(generation)));
            Ok::<(), SinkError>(())
        }) else {
            return Ok(false);
        };
        result?;
        preview.changes.notify();
        Ok(true)
    }

    /// Starts a stopped camera: the selected source is opened again, and the
    /// virtual camera appears with the next frame. Starting a running camera
    /// changes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the selected source cannot be opened, and
    /// the camera then stays stopped.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CameraState, EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.stop();
    /// controller.start()?;
    /// assert_eq!(controller.status().state, CameraState::WaitingForSource);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn start(&self) -> Result<(), SourceError> {
        self.begin(Start::Requested)
    }

    fn begin(&self, start: Start) -> Result<(), SourceError> {
        let resumed = {
            let device = lock(&self.inner.output_device);
            self.inner.source.resume_camera(start, device.as_deref())
        };
        if let Some(resumed) = resumed {
            resumed.publish(|| self.publish_state());
            info!("started the camera with the input that a preview kept open");
            return Ok(());
        }
        if !self.is_stopped() {
            return Ok(());
        }
        let opened = match self.inner.source.selected() {
            Some(name) => {
                let factory = self.source_factory()?;
                Some(self.open_source(factory.as_ref(), &SourceTarget::Named(name))?)
            }
            None => None,
        };
        let info = opened
            .as_ref()
            .map(|(source, _)| source.info().ok_or(SourceError::MissingMetadata))
            .transpose()?;
        let started = {
            let device = lock(&self.inner.output_device);
            self.inner.source.start(start, opened, device.as_deref())
        };
        let Some(started) = started else {
            return Ok(());
        };
        if let Some(info) = info {
            self.show_source(&info);
        }
        started.publish(|| self.publish_state());
        info!("started the camera");
        Ok(())
    }

    /// Returns whether the camera publishes no frames, because it is stopped
    /// or because it is on standby.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(!controller.is_stopped());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.inner.source.is_stopped()
    }

    /// Requests that the pipeline stop cleanly after the current frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.request_shutdown();
    /// assert!(controller.is_shutdown_requested());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn request_shutdown(&self) {
        self.inner.source.request_shutdown();
    }

    /// The stop signal shared by the daemon and pipeline.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(!controller.shutdown_signal().is_requested());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn shutdown_signal(&self) -> SourceStop {
        self.inner.source.shutdown.clone()
    }

    /// Returns `true` once [`PipelineController::request_shutdown`] has been
    /// called.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(!controller.is_shutdown_requested());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn is_shutdown_requested(&self) -> bool {
        self.inner.source.is_shutdown()
    }

    /// Decides what [`crate::DynamicVideoSource`] does next with its source.
    pub(crate) fn next_source_step(&self, has_current: bool) -> SourceStep {
        let (step, changed) = self.inner.source.next_step(has_current);
        if let Some(changed) = changed {
            changed.publish(|| self.publish_state());
        }
        step
    }

    /// Records that a frame arrived from the source, which reports `rate` as
    /// its frame rate and `format` as its capture format.
    fn source_delivered(
        &self,
        generation: SourceGeneration,
        rate: Option<FrameRate>,
        format: Option<CaptureFormat>,
    ) {
        let record = |status: &mut PipelineStatus| {
            if generation != self.current_source_generation() {
                return false;
            }
            let changed = (status.input_frame_rate, status.input_format) != (rate, format);
            status.input_frame_rate = rate;
            status.input_format = format;
            changed
        };
        if let Some(live) = self.inner.source.set_live(generation) {
            live.publish(|| {
                self.publish_state_with(|status| {
                    if generation != self.current_source_generation() {
                        return false;
                    }
                    let had_error = status.source_error.take().is_some();
                    record(status) || had_error
                });
            });
            return;
        }
        self.update_status(record);
    }

    /// Records that the source was dropped because the camera stopped.
    /// Records that the frame thread took a replacement source, which has
    /// not delivered a frame yet.
    pub(crate) fn source_switched(&self) {
        self.mark_depth_stale();
        self.interrupt_frame_stream();
    }

    pub(crate) fn source_released(&self) {
        let released = self.inner.source.released();
        self.interrupt_frame_stream();
        released.publish(|| self.publish_state());
    }

    /// Records that the source of `generation` ended and returns whether the
    /// pipeline waits for another source.
    pub(crate) fn source_ended(&self, generation: SourceGeneration) -> bool {
        let (wait, ended) = self.inner.source.ended(generation);
        self.interrupt_frame_stream();
        ended.publish(|| self.publish_state());
        wait
    }

    /// Records that the source of `generation` failed with `error`, and
    /// returns whether the pipeline waits for another source, as for a source
    /// that ended.
    pub(crate) fn source_failed(&self, generation: SourceGeneration, error: &SourceError) -> bool {
        let reason = error.to_string();
        let (wait, ended) = self.inner.source.ended(generation);
        self.interrupt_frame_stream();
        ended.publish(|| {
            self.publish_state_with(|status| {
                status.source_error.replace(reason.clone()) != Some(reason)
            });
        });
        wait
    }

    pub(crate) fn take_pending_estimator(&self) -> Option<Box<dyn DepthEstimator>> {
        lock(&self.inner.output).pending_estimator.take()
    }

    /// The requested effect, and whether an estimator can give it depth. An
    /// effect that needs depth runs without a known depth until a model is
    /// installed.
    fn frame_effect(&self) -> (Arc<dyn FrameEffect>, bool) {
        let output = lock(&self.inner.output);
        (
            Arc::clone(&output.requested.effect),
            output.can_run(&output.requested),
        )
    }

    /// Applies `change` to the output state and notifies the observer if the
    /// status changed.
    fn change_output(&self, change: impl FnOnce(&mut OutputState)) {
        let snapshot = {
            let mut output = lock(&self.inner.output);
            change(&mut output);
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            output.publish(&mut status).then(|| status.clone())
        };
        if let Some(snapshot) = snapshot {
            self.notify(&snapshot);
        }
        self.publish_state();
    }

    /// Computes the camera state from the source and the output and
    /// publishes it if it changed.
    fn publish_state(&self) {
        self.publish_state_with(|_| false);
    }

    /// Computes the camera state and applies `change` in the same status
    /// update, so observers see both or neither. `change` returns whether it
    /// changed the status.
    fn publish_state_with(&self, change: impl FnOnce(&mut PipelineStatus) -> bool) {
        let snapshot = {
            // Reading the phase and writing the state under the output lock
            // keeps a publisher that read an older phase from overwriting a
            // newer state that another thread published in between.
            let output = lock(&self.inner.output);
            let state = match self.inner.source.phase() {
                Phase::Stopped => CameraState::Stopped,
                Phase::Standby => CameraState::Standby,
                Phase::WaitingForSource => CameraState::WaitingForSource,
                Phase::Live if output.output().is_some() => CameraState::Streaming,
                Phase::Live => CameraState::WaitingForModel,
                Phase::Exited => CameraState::Exited,
            };
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let changed = change(&mut status);
            (std::mem::replace(&mut status.state, state) != state || changed)
                .then(|| status.clone())
        };
        if let Some(snapshot) = snapshot {
            self.notify(&snapshot);
        }
    }

    /// Applies `change` to the status and notifies the observers if it
    /// returns `true`.
    fn update_status(&self, change: impl FnOnce(&mut PipelineStatus) -> bool) {
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            change(&mut status).then(|| status.clone())
        };
        if let Some(snapshot) = snapshot {
            self.notify(&snapshot);
        }
    }

    fn mark_depth_stale(&self) {
        *lock(&self.inner.depth_continuity) = DepthContinuity::Stale;
    }

    /// Returns whether the estimator must reset before its next estimate, and
    /// records that the estimates continue from here.
    fn take_stale_depth(&self) -> bool {
        std::mem::replace(
            &mut *lock(&self.inner.depth_continuity),
            DepthContinuity::Continuous,
        ) == DepthContinuity::Stale
    }

    /// Records that the pipeline loop has ended.
    fn exited(&self) {
        self.inner.source.exit().publish(|| {
            self.publish_state_with(|status| {
                let had_depth_fps = status.depth_fps.take().is_some();
                status.current_fps.take().is_some() || had_depth_fps
            });
        });
    }

    /// Records that the stream of frames reaching the pipeline has been
    /// interrupted, because the source went idle or was replaced. The next
    /// frame starts a new frame-rate measurement.
    pub(crate) fn interrupt_frame_stream(&self) {
        self.inner.frame_epoch.fetch_add(1, Ordering::AcqRel);
        self.update_status(|status| {
            let had_fps = status.current_fps.take().is_some();
            let had_depth_fps = status.depth_fps.take().is_some();
            status.clear_input() || had_fps || had_depth_fps
        });
    }

    fn frame_epoch(&self) -> u64 {
        self.inner.frame_epoch.load(Ordering::Acquire)
    }

    fn record_frame(&self, dimensions: Dimensions, now: Duration, metrics: FrameMetrics) {
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let recovered = metrics.complete && status.frame_error.take().is_some();
            let changed = metrics.interval.is_none()
                || status.frame_dimensions != Some(dimensions)
                || recovered;
            status.frames_processed += 1;
            if let Some(interval) = metrics.interval.filter(|interval| !interval.is_zero()) {
                let seconds = interval.as_secs_f64();
                let smoothed = status
                    .current_fps
                    .map_or(seconds, |previous| 0.65 / previous + 0.35 * seconds);
                status.current_fps = Some(smoothed.recip());
            }
            if let Some(sample) = metrics.depth.and_then(|depth| depth.rate) {
                status.depth_fps = Some(match status.depth_fps {
                    Some(prev) => prev * 0.65 + sample * 0.35,
                    None => sample,
                });
            }
            status.last_inference_ms = metrics.depth.map(|depth| depth.inference_ms);
            status.depth_age_ms = metrics.depth.and_then(|depth| depth.age_ms);
            status.last_effect_ms = Some(metrics.effect_ms);
            status.last_focal_length_px = metrics.depth.map(|depth| depth.focal_length_px);
            status.frame_dimensions = Some(dimensions);
            self.metrics_due(now, changed).then(|| status.clone())
        };
        if let Some(snapshot) = snapshot {
            self.notify(&snapshot);
        }
    }

    /// Counts a frame that was read and not published.
    fn record_dropped(&self, now: Duration) {
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            status.frames_dropped += 1;
            self.metrics_due(now, false).then(|| status.clone())
        };
        if let Some(snapshot) = snapshot {
            self.notify(&snapshot);
        }
    }

    /// Returns whether the observers are due the metrics at `now`, and
    /// records that they receive them: at once if `urgent`, and otherwise at
    /// most once per [`METRICS_INTERVAL`].
    fn metrics_due(&self, now: Duration, urgent: bool) -> bool {
        let mut published = lock(&self.inner.metrics_published);
        let due = urgent
            || published.is_none_or(|previous| now.saturating_sub(previous) >= METRICS_INTERVAL);
        if due {
            *published = Some(now);
        }
        due
    }

    /// Records why a frame was dropped and returns whether the reason differs
    /// from the previous frame's.
    fn record_frame_error(&self, error: String) -> bool {
        let mut changed = false;
        self.update_status(|status| {
            changed = status.frame_error.as_ref() != Some(&error);
            status.frame_error = Some(error);
            changed
        });
        changed
    }

    /// Returns a subscription that wakes whenever the status may have
    /// changed. While frames are processed, the metrics change at most once a
    /// second.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let _changes = controller.subscribe_status();
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn subscribe_status(&self) -> ChangeSubscription {
        self.inner.status_changes.subscribe()
    }

    fn notify(&self, snapshot: &PipelineStatus) {
        if let Some(observer) = &self.inner.observer {
            observer.on_status_changed(snapshot);
        }
        self.inner.status_changes.notify();
    }
}

impl EstimatorSink for PipelineController {
    fn install_estimator(&self, model: ActiveModel, estimator: Box<dyn DepthEstimator>) {
        info!(
            model = %model.id,
            execution_provider = ?model.execution_provider,
            "installed Depth Pro 2 model"
        );
        self.change_output(|state| {
            state.pending_estimator = Some(estimator);
            state.depth = DepthSupply::Models(Some(model));
        });
    }

    fn set_execution_provider(&self, model: &ModelId, provider: ExecutionProvider) {
        self.change_output(|state| {
            if let DepthSupply::Models(Some(active)) = &mut state.depth
                && &active.id == model
            {
                info!(model = %model, execution_provider = %provider, "the model changed its execution provider");
                active.execution_provider = Some(provider);
            }
        });
    }

    fn set_selected_model(&self, model: Option<ModelId>) {
        self.change_output(|state| {
            let DepthSupply::Models(active) = &mut state.depth else {
                return;
            };
            if active.as_ref().is_some_and(ActiveModel::is_loaded) {
                return;
            }
            *active = model.map(|id| ActiveModel {
                id,
                execution_provider: None,
            });
        });
    }
}

impl InputFrames for PipelineController {
    fn latest_input(&self) -> Option<Arc<VideoFrame>> {
        self.inner.input_preview.latest(&self.inner.source)
    }

    fn input_changes(&self) -> ChangeSubscription {
        self.inner.input_preview.changes.subscribe()
    }
}

/// Result of processing one step in [`Pipeline::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// One frame was read, processed, and published.
    Processed,
    /// One frame was read and dropped because its source was replaced or no
    /// output could be produced.
    Dropped,
    /// One frame was read for the input preview while the camera is off.
    Previewed,
    /// The video source reached end-of-stream.
    EndOfStream,
    /// Shutdown was requested via [`PipelineController`].
    Shutdown,
}

/// Core frame-processing pipeline wired entirely through dependency-injection
/// traits.
pub struct Pipeline<S, K, D, C> {
    source: S,
    sink: K,
    estimator: D,
    clock: C,
    controller: PipelineController,
    last_frame: Option<FrameTiming>,
    /// The newest depth map that the estimator finished, which each frame
    /// uses until a newer one finishes.
    depth: Option<LatestDepth>,
    depth_source: Option<SourceGeneration>,
    /// The frames that the estimator took and has not finished, oldest first.
    submitted: VecDeque<Submitted>,
    /// When the pipeline accepted the previous depth map, by its clock.
    last_depth_at: Option<Duration>,
    /// Depth maps per second, measured between the two newest depth maps and
    /// not yet reported in the status.
    depth_rate: Option<f64>,
    /// The map that frames use until the estimator has finished one.
    unknown_depth: Arc<DepthMap>,
}

/// The number of unfinished submissions that the pipeline remembers. An
/// estimator works on one frame at a time and keeps at most one more frame
/// waiting, and a reset can discard a few.
const SUBMISSIONS_KEPT: usize = 4;

/// A frame that the estimator took, and when the pipeline submitted it.
struct Submitted {
    sequence: u64,
    at: Duration,
}

/// A finished depth map, how long the estimator took to produce it, and when
/// the pipeline submitted its frame, if the pipeline knows.
struct LatestDepth {
    map: Arc<DepthMap>,
    inference_ms: f64,
    submitted_at: Option<Duration>,
}

/// What the pipeline measured about the depth map that a frame used.
#[derive(Debug, Clone, Copy)]
struct DepthMetrics {
    inference_ms: f64,
    age_ms: Option<f64>,
    focal_length_px: f32,
    /// Depth maps per second, when a new depth map finished since the
    /// previous frame.
    rate: Option<f64>,
}

/// What the pipeline measured while it processed a frame.
#[derive(Debug, Clone, Copy)]
struct FrameMetrics {
    interval: Option<Duration>,
    effect_ms: f64,
    depth: Option<DepthMetrics>,
    /// Whether the frame had everything that its effect asks for. A frame
    /// whose effect ran without a known depth does not clear the error of
    /// the depth estimator.
    complete: bool,
}

/// When the previous frame was published, and which uninterrupted run of
/// frames it belonged to.
#[derive(Debug, Clone, Copy)]
struct FrameTiming {
    epoch: u64,
    published_at: Duration,
}

impl<S, K, D, C> Pipeline<S, K, D, C>
where
    S: VideoSource,
    K: VideoSink,
    D: AsyncDepthEstimator,
    C: Clock,
{
    /// Creates a new pipeline from injected source, sink, depth estimator,
    /// clock, and controller.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, Pipeline, PipelineController, SystemClock,
    ///     testing::{FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
    /// };
    ///
    /// let source = FakeVideoSource::empty("in", "Input");
    /// let sink = SpyVideoSink::new("out", "Output");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     dp2_core::VideoSink::info(&sink),
    /// )?;
    /// let mut pipeline = Pipeline::new(
    ///     source,
    ///     sink,
    ///     FakeDepthEstimator::constant(2.0, 500.0),
    ///     SystemClock::new(),
    ///     controller,
    /// );
    /// let status = pipeline.run()?;
    /// assert_eq!(status.frames_processed, 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(source: S, sink: K, estimator: D, clock: C, controller: PipelineController) -> Self {
        Self {
            source,
            sink,
            estimator,
            clock,
            controller,
            last_frame: None,
            depth: None,
            depth_source: None,
            submitted: VecDeque::new(),
            last_depth_at: None,
            depth_rate: None,
            unknown_depth: Arc::new(DepthMap::unknown()),
        }
    }

    /// Returns a clone of the pipeline's [`PipelineController`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, Pipeline, PipelineController, SystemClock,
    ///     testing::{FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
    /// };
    ///
    /// let source = FakeVideoSource::empty("in", "Input");
    /// let sink = SpyVideoSink::new("out", "Output");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     dp2_core::VideoSink::info(&sink),
    /// )?;
    /// let pipeline = Pipeline::new(
    ///     source,
    ///     sink,
    ///     FakeDepthEstimator::constant(2.0, 500.0),
    ///     SystemClock::new(),
    ///     controller,
    /// );
    /// assert!(!pipeline.controller().is_shutdown_requested());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn controller(&self) -> PipelineController {
        self.controller.clone()
    }

    /// Consumes the pipeline and returns its injected components for
    /// inspection.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, Pipeline, PipelineController, SystemClock,
    ///     testing::{FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
    /// };
    ///
    /// let source = FakeVideoSource::empty("in", "Input");
    /// let sink = SpyVideoSink::new("out", "Output");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     dp2_core::VideoSink::info(&sink),
    /// )?;
    /// let pipeline = Pipeline::new(
    ///     source,
    ///     sink,
    ///     FakeDepthEstimator::constant(2.0, 500.0),
    ///     SystemClock::new(),
    ///     controller,
    /// );
    /// let (_source, sink, _estimator) = pipeline.into_parts();
    /// assert!(sink.frames().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn into_parts(self) -> (S, K, D) {
        (self.source, self.sink, self.estimator)
    }

    /// Processes a single frame from the source through depth estimation, the
    /// active effect, and the sink.
    ///
    /// # Errors
    ///
    /// Returns a [`PipelineError`] if reading, estimating depth, applying the
    /// effect, or publishing fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     Dimensions, EffectConfig, EffectRegistry, Pipeline, PipelineController, PixelFormat,
    ///     StepOutcome, SystemClock, VideoFrame,
    ///     testing::{FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
    /// };
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(2, 2)?, PixelFormat::Rgb8, 0, 1, vec![0; 12])?;
    /// let source = FakeVideoSource::from_frames("in", "Input", vec![frame]);
    /// let sink = SpyVideoSink::new("out", "Output");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     dp2_core::VideoSink::info(&sink),
    /// )?;
    /// let mut pipeline = Pipeline::new(
    ///     source,
    ///     sink,
    ///     FakeDepthEstimator::constant(2.0, 500.0),
    ///     SystemClock::new(),
    ///     controller,
    /// );
    /// assert_eq!(pipeline.step()?, StepOutcome::Processed);
    /// assert_eq!(pipeline.step()?, StepOutcome::EndOfStream);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn step(&mut self) -> Result<StepOutcome, PipelineError> {
        if self.controller.is_shutdown_requested() {
            return Ok(StepOutcome::Shutdown);
        }

        let generation_before_read = self.controller.current_source_generation();
        let Some(frame) = self.source.next_frame()? else {
            return Ok(StepOutcome::EndOfStream);
        };
        if self.controller.is_shutdown_requested() {
            return Ok(StepOutcome::Shutdown);
        }
        let generation = frame.source_generation().unwrap_or(generation_before_read);
        let frame = Arc::new(frame.with_source_generation(generation));
        if !self.controller.record_input(Arc::clone(&frame), generation) {
            debug!("the input changed while the frame was read; dropping it");
            self.controller.record_dropped(self.clock.now());
            return Ok(StepOutcome::Dropped);
        }
        self.controller.source_delivered(
            generation,
            self.source.frame_rate(),
            self.source.capture_format(),
        );
        if self.controller.is_stopped() {
            return Ok(StepOutcome::Previewed);
        }
        let epoch = self.controller.frame_epoch();

        let _span = info_span!(
            "process_frame",
            sequence = frame.sequence(),
            width = frame.dimensions().width(),
            height = frame.dimensions().height()
        )
        .entered();

        let (effect, has_estimator) = self.controller.frame_effect();
        let (depth, depth_metrics) = if !effect.requires_depth() {
            self.controller.mark_depth_stale();
            (None, None)
        } else if has_estimator {
            match self.depth_for(&frame, generation) {
                Ok((map, metrics)) => (Some(map), metrics),
                Err(outcome) => return Ok(outcome),
            }
        } else {
            self.controller.load_selected_model(frame.dimensions());
            (Some(Arc::clone(&self.unknown_depth)), None)
        };

        let t0 = self.clock.now();
        let output = match effect.apply(&frame, depth.as_deref()) {
            Ok(output) => output,
            Err(err) => return Ok(self.drop_frame(&err)),
        };
        let now = self.clock.now();
        let effect_ms = now.saturating_sub(t0).as_secs_f64() * 1_000.0;

        let interval = self
            .last_frame
            .filter(|previous| previous.epoch == epoch)
            .map(|previous| now.saturating_sub(previous.published_at));

        let dimensions = output.dimensions();
        if !self
            .controller
            .publish_output(&mut self.sink, output, generation)?
        {
            debug!("the camera stopped or changed source while the frame was processed");
            self.controller.record_dropped(now);
            return Ok(StepOutcome::Dropped);
        }
        self.last_frame = Some(FrameTiming {
            epoch,
            published_at: now,
        });
        self.controller.record_frame(
            dimensions,
            now,
            FrameMetrics {
                interval,
                effect_ms,
                depth: depth_metrics,
                complete: depth.is_none() || depth_metrics.is_some(),
            },
        );

        Ok(StepOutcome::Processed)
    }

    /// Collects the depth maps that finished since the previous frame,
    /// submits `frame` to the estimator, and returns the newest finished
    /// depth map, or the map without a known depth until the estimator has
    /// finished one. When the estimator failed, drops the frame and returns
    /// why.
    fn depth_for(
        &mut self,
        frame: &Arc<VideoFrame>,
        generation: SourceGeneration,
    ) -> Result<(Arc<DepthMap>, Option<DepthMetrics>), StepOutcome> {
        let previous = self.depth_source.replace(generation);
        if self.controller.take_stale_depth() || previous.is_some_and(|old| old != generation) {
            debug!("resetting depth estimator temporal state");
            self.estimator.reset();
            self.depth = None;
            self.submitted.clear();
            self.last_depth_at = None;
            self.depth_rate = None;
        }

        let t0 = self.clock.now();
        while let Some(done) = self.estimator.poll() {
            if !self.depth_is_current(&done, generation) {
                continue;
            }
            let submitted_at = self.take_submission(done.sequence);
            if let Err(err) = self.accept_depth(done, t0, Duration::ZERO, submitted_at) {
                return Err(self.drop_frame(&err));
            }
        }
        match self.estimator.submit(frame) {
            Submission::Completed(done) if self.depth_is_current(&done, generation) => {
                let finished = self.clock.now();
                let elapsed = finished.saturating_sub(t0);
                if let Err(err) = self.accept_depth(done, finished, elapsed, Some(t0)) {
                    return Err(self.drop_frame(&err));
                }
            }
            Submission::Taken => self.remember_submission(frame.sequence(), t0),
            Submission::Replaced { sequence } => {
                self.submitted
                    .retain(|submitted| submitted.sequence != sequence);
                self.remember_submission(frame.sequence(), t0);
            }
            Submission::Busy | Submission::Completed(_) => {}
        }
        let Some(latest) = &self.depth else {
            return Ok((Arc::clone(&self.unknown_depth), None));
        };
        let metrics = DepthMetrics {
            inference_ms: latest.inference_ms,
            age_ms: latest
                .submitted_at
                .map(|at| t0.saturating_sub(at).as_secs_f64() * 1_000.0),
            focal_length_px: latest.map.focal_length_px(),
            rate: self.depth_rate.take(),
        };
        Ok((Arc::clone(&latest.map), Some(metrics)))
    }

    fn depth_is_current(&self, done: &CompletedDepth, generation: SourceGeneration) -> bool {
        done.source_generation == Some(generation)
            && generation == self.controller.current_source_generation()
    }

    /// Keeps a finished depth map for this frame and later ones, or returns
    /// the estimator's error. `now` is when the pipeline received the map,
    /// `elapsed` is the time that the pipeline's clock measured when the
    /// estimator finished inside `submit`, and `submitted_at` is when the
    /// pipeline submitted the map's frame.
    fn accept_depth(
        &mut self,
        done: CompletedDepth,
        now: Duration,
        elapsed: Duration,
        submitted_at: Option<Duration>,
    ) -> Result<(), DepthError> {
        let map = done.result?.describing(done.sequence);
        let inference = done.inference.unwrap_or(elapsed);
        if let Some(previous) = self.last_depth_at.replace(now) {
            let interval = now.saturating_sub(previous).as_secs_f64();
            self.depth_rate = (interval > 0.0).then_some(1.0 / interval);
        }
        self.depth = Some(LatestDepth {
            map: Arc::new(map),
            inference_ms: inference.as_secs_f64() * 1_000.0,
            submitted_at,
        });
        Ok(())
    }

    /// Remembers that the estimator took the frame with `sequence` at `at`.
    fn remember_submission(&mut self, sequence: u64, at: Duration) {
        if self.submitted.len() == SUBMISSIONS_KEPT {
            self.submitted.pop_front();
        }
        self.submitted.push_back(Submitted { sequence, at });
    }

    /// When the pipeline submitted the frame with `sequence`. Earlier
    /// submissions are forgotten too, because the estimator finishes frames
    /// in order.
    fn take_submission(&mut self, sequence: u64) -> Option<Duration> {
        let position = self
            .submitted
            .iter()
            .position(|submitted| submitted.sequence == sequence)?;
        self.submitted
            .drain(..=position)
            .next_back()
            .map(|submitted| submitted.at)
    }

    /// Drops a frame that could not be processed. The depth estimator's
    /// temporal state is reset before the next frame, because it no longer
    /// matches the frames that were published.
    fn drop_frame(&mut self, err: &dyn std::fmt::Display) -> StepOutcome {
        self.controller.mark_depth_stale();
        let message = err.to_string();
        if self.controller.record_frame_error(message.clone()) {
            warn!(error = %message, "dropping frames that could not be processed");
        }
        self.controller.record_dropped(self.clock.now());
        StepOutcome::Dropped
    }

    /// Runs [`Pipeline::step`] until the source ends or shutdown is requested.
    ///
    /// # Errors
    ///
    /// Returns the first [`PipelineError`] encountered during processing.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     CameraState, EffectConfig, EffectRegistry, Pipeline, PipelineController, SystemClock,
    ///     testing::{FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
    /// };
    ///
    /// let source = FakeVideoSource::empty("in", "Input");
    /// let sink = SpyVideoSink::new("out", "Output");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     dp2_core::VideoSink::info(&sink),
    /// )?;
    /// let mut pipeline = Pipeline::new(
    ///     source,
    ///     sink,
    ///     FakeDepthEstimator::constant(2.0, 500.0),
    ///     SystemClock::new(),
    ///     controller,
    /// );
    /// let final_status = pipeline.run()?;
    /// assert_eq!(final_status.state, CameraState::Exited);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(&mut self) -> Result<PipelineStatus, PipelineError> {
        let result = loop {
            match self.step() {
                Ok(StepOutcome::Processed | StepOutcome::Dropped | StepOutcome::Previewed) => {}
                Ok(StepOutcome::EndOfStream | StepOutcome::Shutdown) => {
                    break Ok(());
                }
                Err(err) => break Err(err),
            }
        };
        self.controller.exited();
        result?;
        Ok(self.controller.status())
    }
}

/// Looks up the description of `target`, or of the first source when
/// `target` is `None`, without opening it.
fn describe_source(
    factory: &dyn SourceFactory,
    target: &SourceTarget,
) -> Result<SourceInfo, SourceError> {
    let sources = factory.list_sources()?;
    let found = match target {
        SourceTarget::Named(name) => sources.into_iter().find(|source| &source.name == name),
        SourceTarget::Default => sources.into_iter().next(),
    };
    found
        .map(|source| SourceInfo {
            name: source.name,
            description: source.description,
        })
        .ok_or_else(|| match target {
            SourceTarget::Named(name) => SourceError::UnknownSource(name.clone()),
            SourceTarget::Default => SourceError::NoDefaultSource,
        })
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeMap, VecDeque},
        time::Duration,
    };

    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        AsyncDepthEstimator, CaptureFormat, Colormap, CompletedDepth, DepthError, DepthMapConfig,
        DepthRange, EffectId, PixelFormat, Submission, VideoFrame,
        testing::{
            FakeClock, FakeDepthEstimator, FakeModelControl, FakeVideoSource, SpyObserver,
            SpyVideoSink,
        },
    };

    #[test]
    fn a_fallback_changes_the_active_models_provider_only() -> Result<(), Box<dyn std::error::Error>>
    {
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )
        .models(Arc::new(FakeModelControl::new()))
        .build()?;
        let small = ModelId::new("s");
        controller.install_estimator(
            ActiveModel {
                id: small.clone(),
                execution_provider: Some(ExecutionProvider::Migraphx),
            },
            Box::new(FakeDepthEstimator::constant(2.0, 500.0)),
        );

        controller.set_execution_provider(&ModelId::new("b"), ExecutionProvider::Cuda);
        controller.set_execution_provider(&small, ExecutionProvider::Cpu);

        assert_eq!(
            controller.status().active_model,
            Some(ActiveModel {
                id: small,
                execution_provider: Some(ExecutionProvider::Cpu),
            })
        );
        Ok(())
    }

    fn test_frame(seq: u64, rgb: [u8; 3]) -> Result<VideoFrame, Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let mut pixels = Vec::with_capacity(6);
        pixels.extend_from_slice(&rgb);
        pixels.extend_from_slice(&rgb);
        Ok(VideoFrame::packed(
            dims,
            PixelFormat::Rgb8,
            seq * 33_000_000,
            seq,
            pixels,
        )?)
    }

    #[test]
    fn output_rate_uses_the_intervals_between_frames() -> Result<(), Box<dyn std::error::Error>> {
        let frames = (1..=3)
            .map(|sequence| test_frame(sequence, [10, 20, 30]))
            .collect::<Result<Vec<_>, _>>()?;
        let source = FakeVideoSource::from_frames("cam0", "Test Camera", frames);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let clock = FakeClock::with_step(Duration::from_millis(5));
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )?;
        let mut pipeline = Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            clock.clone(),
            controller.clone(),
        );

        let mut rates = Vec::new();
        for delay_ms in [0, 90, 0] {
            clock.advance(Duration::from_millis(delay_ms));
            assert_eq!(pipeline.step()?, StepOutcome::Processed);
            rates.push(
                controller
                    .status()
                    .current_fps
                    .map(|fps| (fps * 100.0).round() / 100.0),
            );
        }

        assert_eq!(rates, vec![None, Some(10.0), Some(14.6)]);
        Ok(())
    }

    /// A greyscale depth map over 1 m to 4 m.
    fn grey_depth_map(invert: bool) -> EffectConfig {
        EffectConfig::DepthMap(DepthMapConfig {
            colormap: Colormap::Grayscale,
            range: Some(DepthRange::new(1.0, 4.0).expect("1 m to 4 m is a valid range")),
            invert,
        })
    }

    #[test]
    fn pipeline_runs_depth_and_swaps_effects_at_runtime() -> Result<(), Box<dyn std::error::Error>>
    {
        let f1 = test_frame(1, [10, 20, 30])?;
        let f2 = test_frame(2, [40, 50, 60])?;
        let f3 = test_frame(3, [70, 80, 90])?;

        let source = FakeVideoSource::from_frames("cam0", "Test Camera", vec![f1, f2.clone(), f3]);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let estimator = FakeDepthEstimator::horizontal_gradient(1.0, 4.0, 600.0);
        let clock = FakeClock::with_step(Duration::from_millis(5));
        let observer = Arc::new(SpyObserver::new());

        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )
        .observer(observer.clone())
        .build()?;

        let mut pipeline = Pipeline::new(source, sink, estimator, clock, controller.clone());

        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        controller.set_effect(EffectConfig::Passthrough)?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        controller.set_effect(grey_depth_map(true))?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);
        assert_eq!(pipeline.step()?, StepOutcome::EndOfStream);

        let (_src, sink, estimator) = pipeline.into_parts();
        assert_eq!(estimator.estimate_calls(), 2);
        assert_eq!(estimator.reset_calls(), 1);
        assert_eq!(
            sink.frames(),
            &[
                VideoFrame::packed(
                    Dimensions::new(2, 1)?,
                    PixelFormat::Rgb8,
                    33_000_000,
                    1,
                    vec![255, 255, 255, 0, 0, 0],
                )?,
                f2,
                VideoFrame::packed(
                    Dimensions::new(2, 1)?,
                    PixelFormat::Rgb8,
                    99_000_000,
                    3,
                    vec![0, 0, 0, 255, 255, 255],
                )?,
            ]
        );
        assert_eq!(
            controller.status(),
            PipelineStatus {
                state: CameraState::Streaming,
                camera_discovery_issue: None,
                source: None,
                sink: SinkInfo {
                    name: "dp2-out".into(),
                    description: "Depth Camera".into(),
                },
                active_effect: grey_depth_map(true),
                active_model: None,
                frames_processed: 3,
                frames_dropped: 0,
                current_fps: Some(1_000.0 / 13.5),
                depth_fps: None,
                input_frame_rate: None,
                input_format: None,
                last_inference_ms: Some(5.0),
                depth_age_ms: Some(0.0),
                last_effect_ms: Some(5.0),
                last_focal_length_px: Some(600.0),
                frame_dimensions: Some(Dimensions::new(2, 1)?),
                frame_error: None,
                source_error: None,
                motion_compensation: false,
                standby_after: IdleDelay::Never,
                release_model_after: IdleDelay::Never,
            }
        );
        let published: Vec<(CameraState, String, u64)> = observer
            .snapshots()
            .into_iter()
            .map(|s| {
                (
                    s.state,
                    s.active_effect.id().to_string(),
                    s.frames_processed,
                )
            })
            .collect();
        assert_eq!(
            published,
            vec![
                (CameraState::Streaming, "depth-map".to_owned(), 0),
                (CameraState::Streaming, "depth-map".to_owned(), 1),
                (CameraState::Streaming, "passthrough".to_owned(), 1),
                (CameraState::Streaming, "depth-map".to_owned(), 2),
            ]
        );
        Ok(())
    }

    /// Fails the first `failures` estimates, then delegates to `inner`.
    struct FlakyEstimator {
        failures: usize,
        inner: FakeDepthEstimator,
    }

    impl DepthEstimator for FlakyEstimator {
        fn estimate(&mut self, frame: &VideoFrame) -> Result<crate::DepthMap, crate::DepthError> {
            if self.failures > 0 {
                self.failures -= 1;
                return Err(crate::DepthError::Inference(crate::ErrorCause::new(
                    std::io::Error::other("GPU reset"),
                )));
            }
            self.inner.estimate(frame)
        }

        fn reset(&mut self) {
            DepthEstimator::reset(&mut self.inner);
        }
    }

    /// A depth supply that returns scripted submissions and results, and
    /// counts its resets.
    struct ScriptedDepth {
        submissions: VecDeque<Submission>,
        polls: VecDeque<Option<CompletedDepth>>,
        resets: usize,
    }

    impl AsyncDepthEstimator for ScriptedDepth {
        fn submit(&mut self, _: &Arc<VideoFrame>) -> Submission {
            self.submissions.pop_front().unwrap_or(Submission::Busy)
        }

        fn poll(&mut self) -> Option<CompletedDepth> {
            self.polls.pop_front().flatten()
        }

        fn reset(&mut self) {
            self.resets += 1;
        }
    }

    fn one_metre(sequence: u64) -> Result<CompletedDepth, Box<dyn std::error::Error>> {
        at_depth(sequence, 1.0)
    }

    /// A finished depth map for frame `sequence` with every pixel at
    /// `metres`.
    fn at_depth(sequence: u64, metres: f32) -> Result<CompletedDepth, Box<dyn std::error::Error>> {
        Ok(CompletedDepth {
            sequence,
            source_generation: Some(SourceGeneration::default()),
            result: Ok(crate::DepthMap::new(
                Dimensions::new(2, 1)?,
                vec![metres; 2],
                500.0,
            )?),
            inference: Some(Duration::from_millis(40)),
        })
    }

    #[test]
    fn the_latest_input_frame_is_available_to_the_model_manager()
    -> Result<(), Box<dyn std::error::Error>> {
        let frame = test_frame(1, [1, 2, 3])?;
        let source = FakeVideoSource::from_frames("cam0", "Test Camera", vec![frame.clone()]);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let before = controller.latest_input();
        let mut pipeline = Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(1.0, 500.0),
            FakeClock::with_step(Duration::from_millis(1)),
            controller.clone(),
        );

        pipeline.step()?;

        assert_eq!(
            (before, controller.latest_input().as_deref()),
            (None, Some(&frame))
        );
        Ok(())
    }

    #[test]
    fn frames_keep_the_newest_depth_while_the_estimator_is_busy()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![
                test_frame(1, [1, 2, 3])?,
                test_frame(2, [4, 5, 6])?,
                test_frame(3, [7, 8, 9])?,
            ],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([Submission::Taken, Submission::Busy, Submission::Busy]),
            polls: VecDeque::from([None, Some(one_metre(1)?), None]),
            resets: 0,
        };
        let mut pipeline = Pipeline::new(
            source,
            sink,
            depth,
            FakeClock::with_step(Duration::from_millis(1)),
            controller,
        );

        let outcomes = [pipeline.step()?, pipeline.step()?, pipeline.step()?];

        let (_source, sink, depth) = pipeline.into_parts();
        let output = |sequence: u64| {
            VideoFrame::packed(
                Dimensions::new(2, 1)?,
                PixelFormat::Rgb8,
                sequence * 33_000_000,
                sequence,
                vec![255; 6],
            )
        };
        let unknown = VideoFrame::packed(
            Dimensions::new(2, 1)?,
            PixelFormat::Rgb8,
            33_000_000,
            1,
            vec![0; 6],
        )?;
        assert_eq!(
            (outcomes, sink.frames(), depth.resets),
            (
                [StepOutcome::Processed; 3],
                &[unknown, output(2)?, output(3)?][..],
                0,
            )
        );
        Ok(())
    }

    /// The sequence number of a frame that an effect processed, and the
    /// sequence number of the frame that its depth map describes.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Applied {
        frame: u64,
        depth_of: Option<u64>,
    }

    /// Records each frame that an effect processes.
    struct DepthFrames {
        inner: Box<dyn FrameEffect>,
        seen: Arc<Mutex<Vec<Applied>>>,
    }

    impl FrameEffect for DepthFrames {
        fn descriptor(&self) -> EffectDescriptor {
            self.inner.descriptor()
        }

        fn apply(
            &self,
            input: &VideoFrame,
            depth: Option<&crate::DepthMap>,
        ) -> Result<VideoFrame, EffectError> {
            lock(&self.seen).push(Applied {
                frame: input.sequence(),
                depth_of: depth.and_then(crate::DepthMap::frame_sequence),
            });
            self.inner.apply(input, depth)
        }
    }

    #[test]
    fn frames_before_the_first_depth_map_are_published_with_no_depth_known()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![test_frame(1, [1, 2, 3])?, test_frame(2, [4, 5, 6])?],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([Submission::Taken, Submission::Busy]),
            polls: VecDeque::from([None, Some(one_metre(1)?)]),
            resets: 0,
        };
        let mut pipeline = Pipeline::new(
            source,
            sink,
            depth,
            FakeClock::with_step(Duration::from_millis(1)),
            controller.clone(),
        );

        let outcomes = [pipeline.step()?, pipeline.step()?];

        let (_source, sink, _depth) = pipeline.into_parts();
        let published: Vec<Vec<u8>> = sink
            .frames()
            .iter()
            .map(|frame| frame.data().map(<[u8]>::to_vec))
            .collect::<Result<_, _>>()?;
        // The depth map effect draws unknown depth as black and, with one
        // depth for the whole map, the known depth as white.
        assert_eq!(
            (outcomes, published, controller.status().frames_dropped),
            (
                [StepOutcome::Processed, StepOutcome::Processed],
                vec![vec![0; 6], vec![255; 6]],
                0
            )
        );
        Ok(())
    }

    #[test]
    fn an_effect_learns_which_frame_its_depth_map_describes()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![
                test_frame(1, [1, 2, 3])?,
                test_frame(2, [4, 5, 6])?,
                test_frame(3, [7, 8, 9])?,
            ],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&seen);
        let registry = EffectRegistry::with_builtin_effects().with_decorator(move |inner| {
            Box::new(DepthFrames {
                inner,
                seen: Arc::clone(&recorded),
            })
        });
        let controller = PipelineController::new(registry, grey_depth_map(false), sink.info())?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([Submission::Taken, Submission::Busy, Submission::Busy]),
            polls: VecDeque::from([None, Some(one_metre(1)?), None]),
            resets: 0,
        };
        let mut pipeline = Pipeline::new(
            source,
            sink,
            depth,
            FakeClock::with_step(Duration::from_millis(1)),
            controller,
        );

        for _ in 0..3 {
            pipeline.step()?;
        }

        let applied = |frame, depth_of| Applied { frame, depth_of };
        assert_eq!(
            *lock(&seen),
            [applied(1, None), applied(2, Some(1)), applied(3, Some(1))]
        );
        Ok(())
    }

    #[test]
    fn the_status_reports_how_old_the_depth_map_is() -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![
                test_frame(1, [1, 2, 3])?,
                test_frame(2, [4, 5, 6])?,
                test_frame(3, [7, 8, 9])?,
            ],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([Submission::Taken, Submission::Busy, Submission::Busy]),
            polls: VecDeque::from([None, Some(one_metre(1)?), None]),
            resets: 0,
        };
        let clock = FakeClock::with_step(Duration::ZERO);
        let mut pipeline = Pipeline::new(source, sink, depth, clock.clone(), controller.clone());

        let mut ages = Vec::new();
        for _ in 0..3 {
            pipeline.step()?;
            ages.push(controller.status().depth_age_ms);
            clock.advance(Duration::from_millis(40));
        }

        assert_eq!(ages, [None, Some(40.0), Some(80.0)]);
        Ok(())
    }

    #[test]
    fn the_depth_age_counts_from_the_frame_that_the_estimator_finished()
    -> Result<(), Box<dyn std::error::Error>> {
        let frames = (1..=6)
            .map(|sequence| test_frame(sequence, [1, 2, 3]))
            .collect::<Result<Vec<_>, _>>()?;
        let source = FakeVideoSource::from_frames("cam0", "Test Camera", frames);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([
                Submission::Taken,
                Submission::Taken,
                Submission::Replaced { sequence: 2 },
                Submission::Replaced { sequence: 3 },
                Submission::Replaced { sequence: 4 },
                Submission::Replaced { sequence: 5 },
            ]),
            polls: VecDeque::from([None, None, None, None, None, Some(one_metre(1)?)]),
            resets: 0,
        };
        let clock = FakeClock::with_step(Duration::ZERO);
        let mut pipeline = Pipeline::new(source, sink, depth, clock.clone(), controller.clone());

        let mut ages = Vec::new();
        for _ in 0..6 {
            pipeline.step()?;
            ages.push(controller.status().depth_age_ms);
            clock.advance(Duration::from_millis(40));
        }

        assert_eq!(ages, [None, None, None, None, None, Some(200.0)]);
        Ok(())
    }

    #[test]
    fn a_frame_uses_the_newest_of_the_depth_maps_that_finished_before_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![test_frame(1, [1, 2, 3])?, test_frame(2, [4, 5, 6])?],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([Submission::Taken, Submission::Taken]),
            polls: VecDeque::from([None, Some(at_depth(0, 1.0)?), Some(at_depth(1, 4.0)?)]),
            resets: 0,
        };
        let mut pipeline = Pipeline::new(
            source,
            sink,
            depth,
            FakeClock::with_step(Duration::from_millis(1)),
            controller.clone(),
        );

        let outcomes = [pipeline.step()?, pipeline.step()?];

        let (_source, sink, _depth) = pipeline.into_parts();
        // The first frame has no depth yet, and the second is four metres
        // away, which is the far end of the range. Both are black.
        let black = |sequence: u64| {
            VideoFrame::packed(
                Dimensions::new(2, 1)?,
                PixelFormat::Rgb8,
                sequence * 33_000_000,
                sequence,
                vec![0; 6],
            )
        };
        assert_eq!(
            (
                outcomes,
                sink.frames(),
                controller.status().last_inference_ms
            ),
            (
                [StepOutcome::Processed; 2],
                &[black(1)?, black(2)?][..],
                Some(40.0),
            )
        );
        Ok(())
    }

    #[test]
    fn the_status_reports_how_often_depth_maps_finish() -> Result<(), Box<dyn std::error::Error>> {
        let frames = (1..=4)
            .map(|sequence| test_frame(sequence, [1, 2, 3]))
            .collect::<Result<Vec<_>, _>>()?;
        let source = FakeVideoSource::from_frames("cam0", "Test Camera", frames);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([
                Submission::Taken,
                Submission::Busy,
                Submission::Taken,
                Submission::Busy,
            ]),
            polls: VecDeque::from([None, Some(one_metre(1)?), None, None, Some(one_metre(3)?)]),
            resets: 0,
        };
        let clock = FakeClock::with_step(Duration::ZERO);
        let mut pipeline = Pipeline::new(source, sink, depth, clock.clone(), controller.clone());

        let mut rates = Vec::new();
        for _ in 0..4 {
            pipeline.step()?;
            rates.push(controller.status().depth_fps);
            clock.advance(Duration::from_millis(40));
        }

        assert_eq!(rates, [None, None, None, Some(12.5)]);
        Ok(())
    }

    #[test]
    fn a_failed_depth_result_drops_the_frame_and_resets_the_estimator()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![test_frame(1, [1, 2, 3])?, test_frame(2, [4, 5, 6])?],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let depth = ScriptedDepth {
            submissions: VecDeque::from([Submission::Taken, Submission::Taken]),
            polls: VecDeque::from([
                Some(CompletedDepth {
                    sequence: 0,
                    source_generation: Some(SourceGeneration::default()),
                    result: Err(DepthError::NoModelLoaded),
                    inference: None,
                }),
                None,
            ]),
            resets: 0,
        };
        let mut pipeline = Pipeline::new(
            source,
            sink,
            depth,
            FakeClock::with_step(Duration::from_millis(1)),
            controller.clone(),
        );

        let outcomes = [pipeline.step()?, pipeline.step()?];

        let (_source, sink, depth) = pipeline.into_parts();
        assert_eq!(
            (
                outcomes,
                sink.frames().len(),
                depth.resets,
                controller.status().frame_error
            ),
            // The next frame is published without a known depth, and the
            // estimator's error stays in the status.
            (
                [StepOutcome::Dropped, StepOutcome::Processed],
                1,
                1,
                Some("no Depth Pro 2 model is loaded".to_owned()),
            )
        );
        Ok(())
    }

    #[test]
    fn a_failed_inference_drops_the_frame_and_the_pipeline_continues()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = FakeVideoSource::from_frames(
            "cam0",
            "Test Camera",
            vec![test_frame(1, [1, 2, 3])?, test_frame(2, [4, 5, 6])?],
        );
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::DepthMap(DepthMapConfig {
                colormap: Colormap::Grayscale,
                range: Some(DepthRange::new(1.0, 4.0)?),
                invert: false,
            }),
            sink.info(),
        )?;
        let mut pipeline = Pipeline::new(
            source,
            sink,
            FlakyEstimator {
                failures: 1,
                inner: FakeDepthEstimator::constant(1.0, 500.0),
            },
            FakeClock::with_step(Duration::from_millis(1)),
            controller.clone(),
        );

        let failed = (pipeline.step()?, controller.status().frame_error);
        let recovered = (pipeline.step()?, controller.status().frame_error);

        let (_source, sink, estimator) = pipeline.into_parts();
        assert_eq!(
            (
                failed,
                recovered,
                sink.frames(),
                estimator.inner.reset_calls()
            ),
            (
                (
                    StepOutcome::Dropped,
                    Some("depth estimation failed: GPU reset".to_owned())
                ),
                (StepOutcome::Processed, None),
                &[VideoFrame::packed(
                    Dimensions::new(2, 1)?,
                    PixelFormat::Rgb8,
                    66_000_000,
                    2,
                    vec![255; 6],
                )?][..],
                1,
            )
        );
        Ok(())
    }

    #[test]
    fn metrics_are_published_at_most_once_a_second() -> Result<(), Box<dyn std::error::Error>> {
        let frames = (1..=4)
            .map(|seq| test_frame(seq, [1, 2, 3]))
            .collect::<Result<Vec<_>, _>>()?;
        let source = FakeVideoSource::from_frames("cam0", "Test Camera", frames);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let observer = Arc::new(SpyObserver::new());
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )
        .observer(observer.clone())
        .build()?;
        let clock = FakeClock::with_step(Duration::from_millis(10));
        let mut pipeline = Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            clock.clone(),
            controller,
        );

        pipeline.step()?;
        pipeline.step()?;
        clock.advance(Duration::from_secs(1));
        pipeline.step()?;
        pipeline.step()?;

        let published: Vec<u64> = observer
            .snapshots()
            .into_iter()
            .map(|status| status.frames_processed)
            .collect();
        assert_eq!(published, vec![0, 1, 3]);
        Ok(())
    }

    #[test]
    fn the_status_reports_the_sources_format_until_the_camera_stops()
    -> Result<(), Box<dyn std::error::Error>> {
        let rate = FrameRate::new(30_000, 1001);
        let source =
            FakeVideoSource::from_frames("cam0", "Test Camera", vec![test_frame(1, [1, 2, 3])?])
                .with_frame_rate(rate)
                .with_capture_format(CaptureFormat::Mjpeg);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )
        .build()?;
        let mut pipeline = Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(10)),
            controller.clone(),
        );

        pipeline.step()?;
        let status = controller.status();
        let streaming = (status.input_frame_rate, status.input_format);
        controller.stop();
        let status = controller.status();
        let stopped = (status.input_frame_rate, status.input_format);

        assert_eq!(
            (streaming, stopped),
            ((rate, Some(CaptureFormat::Mjpeg)), (None, None))
        );
        Ok(())
    }

    #[test]
    fn the_estimator_resets_after_a_request_and_after_frames_without_depth()
    -> Result<(), Box<dyn std::error::Error>> {
        let frames = (1..=5)
            .map(|seq| test_frame(seq, [1, 2, 3]))
            .collect::<Result<Vec<_>, _>>()?;
        let source = FakeVideoSource::from_frames("cam0", "Test Camera", frames);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            grey_depth_map(false),
            sink.info(),
        )?;
        let mut pipeline = Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );

        pipeline.step()?;
        controller.request_depth_reset();
        pipeline.step()?;
        controller.set_effect(EffectConfig::Passthrough)?;
        pipeline.step()?;
        controller.set_effect(grey_depth_map(false))?;
        pipeline.step()?;
        pipeline.step()?;

        let (_source, _sink, estimator) = pipeline.into_parts();
        assert_eq!(estimator.reset_calls(), 2);
        Ok(())
    }

    #[test]
    fn shutdown_stops_before_reading_next_frame() -> Result<(), Box<dyn std::error::Error>> {
        let source =
            FakeVideoSource::from_frames("cam0", "Test Camera", vec![test_frame(1, [1, 2, 3])?]);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )?;
        controller.request_shutdown();

        let mut pipeline = Pipeline::new(
            source,
            sink,
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(1)),
            controller,
        );
        assert_eq!(pipeline.step()?, StepOutcome::Shutdown);
        let (_src, sink, _est) = pipeline.into_parts();
        assert_eq!(sink.frames(), &[]);
        Ok(())
    }

    #[test]
    fn requesting_the_requested_effect_changes_nothing() -> Result<(), Box<dyn std::error::Error>> {
        let observer = Arc::new(SpyObserver::new());
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )
        .observer(observer.clone())
        .build()?;

        let applied = controller.set_effect(EffectConfig::Passthrough)?;

        assert_eq!(
            (applied, observer.snapshots()),
            (EffectConfig::Passthrough, Vec::new())
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::unknown_name(
        SourceTarget::named("missing").expect("a test source has a name"),
        SourceError::UnknownSource(SourceName::new("missing").expect("a test source has a name"))
    )]
    #[case::no_default(SourceTarget::Default, SourceError::NoDefaultSource)]
    fn selecting_a_missing_source_while_stopped_names_the_problem(
        #[case] target: SourceTarget,
        #[case] expected: SourceError,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )
        .sources(Arc::new(crate::testing::FakeSourceFactory::new()))
        .build()?;
        controller.stop();

        assert_eq!(controller.switch_source(&target), Err(expected));
        Ok(())
    }

    #[test]
    fn invalid_effect_swap_preserves_existing_effect() -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )?;

        let err = controller.set_effect(EffectConfig::Custom {
            id: EffectId::new("depth-fog"),
            parameters: BTreeMap::from([("density".to_owned(), "thick".to_owned())]),
        });
        assert_eq!(
            (err, controller.active_effect()),
            (
                Err(EffectError::InvalidParameter {
                    effect: EffectId::new("depth-fog"),
                    key: "density".into(),
                    value: "thick".into(),
                    expected: "light, medium or heavy".into(),
                }),
                EffectConfig::Passthrough
            )
        );
        Ok(())
    }
}
