// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tracing::{debug, info, info_span, warn};

use crate::{
    ChangeNotifier, ChangeSubscription, Clock, DepthEstimator, Dimensions, EffectConfig,
    EffectDescriptor, EffectError, EffectRegistry, EstimatorSink, FrameEffect, FrameError,
    JobHandle, JobId, ModelControl, ModelControlError, ModelDescriptor, ModelId, ModelsSnapshot,
    OutputDevice, PipelineError, PreviewFrame, SinkInfo, SourceError, SourceFactory, SourceInfo,
    VideoDeviceDescriptor, VideoFrame, VideoSink, VideoSource, downsample_preview,
};

/// Snapshot of the pipeline's runtime configuration and metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStatus {
    /// Whether the processing loop is currently active.
    pub running: bool,
    /// Whether the camera is stopped. While it is stopped, the pipeline
    /// releases the input source and closes the virtual camera.
    pub stopped: bool,
    /// Input video source metadata.
    pub source: SourceInfo,
    /// Output video sink metadata.
    pub sink: SinkInfo,
    /// The requested frame effect configuration.
    pub active_effect: EffectConfig,
    /// The effect that produces the published frames. It differs from
    /// `active_effect` while the requested effect waits for a depth model, and
    /// it is `None` until an effect can produce output, so no frames are
    /// published.
    pub output_effect: Option<EffectConfig>,
    /// Currently loaded Depth Pro 2 model identifier, if known.
    pub active_model: Option<ModelId>,
    /// Total frames successfully processed and published.
    pub frames_processed: u64,
    /// Smoothed output frame rate in frames per second.
    pub current_fps: Option<f64>,
    /// Most recent depth inference duration in milliseconds.
    pub last_inference_ms: Option<f64>,
    /// Most recent frame effect duration in milliseconds.
    pub last_effect_ms: Option<f64>,
    /// Most recent focal length in pixels reported by the depth estimator.
    pub last_focal_length_px: Option<f32>,
    /// Dimensions of the most recently processed frame.
    pub frame_dimensions: Option<Dimensions>,
    /// Why the most recent frame was dropped, until a frame is published
    /// again. Depth estimation and effects can fail for a single frame, and
    /// the pipeline drops that frame and continues.
    pub frame_error: Option<String>,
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
    /// A [`ModelControl`] installs models. The value is the installed model,
    /// which is `None` until the first model is installed.
    Models(Option<ModelId>),
}

/// The effect that was requested, the effect that produces output, and the
/// depth supply that decides whether a depth effect can run.
struct OutputState {
    requested: BuiltEffect,
    output: Option<BuiltEffect>,
    depth: DepthSupply,
    /// An installed estimator that the pipeline loop has not yet taken.
    pending_estimator: Option<Box<dyn DepthEstimator>>,
}

impl OutputState {
    fn can_run(&self, effect: &BuiltEffect) -> bool {
        !effect.effect.requires_depth() || self.depth != DepthSupply::Models(None)
    }

    /// Cuts over to the requested effect once it can run. Until then the
    /// previous output effect continues if it can still run, and otherwise
    /// the pipeline produces no output.
    fn reconcile(&mut self) {
        if self.can_run(&self.requested) {
            self.output = Some(self.requested.clone());
            return;
        }
        if self
            .output
            .as_ref()
            .is_some_and(|output| !self.can_run(output))
        {
            self.output = None;
        }
    }

    /// Copies the effects and the installed model into `status` and returns
    /// whether anything changed.
    fn publish(&self, status: &mut PipelineStatus) -> bool {
        let active_effect = self.requested.config.clone();
        let output_effect = self.output.as_ref().map(|output| output.config.clone());
        let active_model = match &self.depth {
            DepthSupply::Models(model) => model.clone(),
            DepthSupply::Fixed => None,
        };
        let changed = status.active_effect != active_effect
            || status.output_effect != output_effect
            || status.active_model != active_model;
        status.active_effect = active_effect;
        status.output_effect = output_effect;
        status.active_model = active_model;
        changed
    }
}

struct ControllerInner {
    registry: EffectRegistry,
    output: Mutex<OutputState>,
    status: RwLock<PipelineStatus>,
    observer: RwLock<Option<Arc<dyn StateObserver>>>,
    source_factory: RwLock<Option<Arc<dyn SourceFactory>>>,
    output_device: RwLock<Option<Arc<dyn OutputDevice>>>,
    /// The source to read, as last chosen with `switch_source`.
    selected_source: Mutex<Option<String>>,
    stopped: AtomicBool,
    model_control: RwLock<Option<Arc<dyn ModelControl>>>,
    pending_source: Mutex<Option<Box<dyn VideoSource>>>,
    source_live: AtomicBool,
    latest_output: RwLock<Option<Arc<VideoFrame>>>,
    source_condvar: Condvar,
    source_generation: AtomicU64,
    frame_epoch: AtomicU64,
    stay_alive_when_idle: AtomicBool,
    reset_depth: AtomicBool,
    shutdown: AtomicBool,
}

/// Thread-safe handle shared between the video pipeline loop and external
/// control planes such as the Varlink service.
#[derive(Clone)]
pub struct PipelineController {
    inner: Arc<ControllerInner>,
}

impl PipelineController {
    /// Creates a controller with `registry` and validates `initial_effect`.
    ///
    /// # Errors
    ///
    /// Returns an [`EffectError`] if `initial_effect` cannot be constructed by
    /// `registry`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "cam0".into(),
    ///         description: "Camera".into(),
    ///     },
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
        source: SourceInfo,
        sink: SinkInfo,
    ) -> Result<Self, EffectError> {
        let initial = BuiltEffect {
            effect: Arc::from(registry.build(&initial_effect)?),
            config: initial_effect.clone(),
        };
        let status = PipelineStatus {
            running: false,
            stopped: false,
            source,
            sink,
            active_effect: initial_effect.clone(),
            output_effect: Some(initial_effect),
            active_model: None,
            frames_processed: 0,
            current_fps: None,
            last_inference_ms: None,
            last_effect_ms: None,
            last_focal_length_px: None,
            frame_dimensions: None,
            frame_error: None,
        };

        Ok(Self {
            inner: Arc::new(ControllerInner {
                registry,
                output: Mutex::new(OutputState {
                    requested: initial.clone(),
                    output: Some(initial),
                    depth: DepthSupply::Fixed,
                    pending_estimator: None,
                }),
                status: RwLock::new(status),
                observer: RwLock::new(None),
                source_factory: RwLock::new(None),
                output_device: RwLock::new(None),
                selected_source: Mutex::new(None),
                stopped: AtomicBool::new(false),
                model_control: RwLock::new(None),
                pending_source: Mutex::new(None),
                source_live: AtomicBool::new(false),
                latest_output: RwLock::new(None),
                source_condvar: Condvar::new(),
                source_generation: AtomicU64::new(0),
                frame_epoch: AtomicU64::new(0),
                stay_alive_when_idle: AtomicBool::new(false),
                reset_depth: AtomicBool::new(false),
                shutdown: AtomicBool::new(false),
            }),
        })
    }

    /// Attaches a [`SourceFactory`] enabling runtime source discovery, camera
    /// switching, and looping video file import.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeSourceFactory,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "none".into(),
    ///         description: "None".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_source_factory(Arc::new(FakeSourceFactory::new()));
    /// assert!(controller.list_sources()?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_source_factory(&self, factory: Arc<dyn SourceFactory>) {
        let mut guard = self
            .inner
            .source_factory
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(factory);
    }

    /// Attaches the [`ModelControl`] that lists models and runs model jobs.
    /// From then on depth comes from the models that the control installs,
    /// and an effect that requires depth produces no output until the first
    /// model is installed.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_model_control(Arc::new(FakeModelControl::new()));
    /// assert!(controller.list_models().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_model_control(&self, control: Arc<dyn ModelControl>) {
        let mut guard = self
            .inner
            .model_control
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(control);
        drop(guard);

        self.change_output(|state| {
            if state.depth == DepthSupply::Fixed {
                state.depth = DepthSupply::Models(None);
            }
        });
    }

    /// Configures whether [`crate::DynamicVideoSource`] stays alive waiting for
    /// a new source when the current source ends (useful for socket-activated
    /// daemons).
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_stay_alive_when_idle(true);
    /// assert!(controller.stays_alive_when_idle());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_stay_alive_when_idle(&self, stay_alive: bool) {
        self.inner
            .stay_alive_when_idle
            .store(stay_alive, Ordering::Release);
    }

    /// Returns whether the pipeline waits for a new source after end-of-stream.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(!controller.stays_alive_when_idle());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub fn stays_alive_when_idle(&self) -> bool {
        self.inner.stay_alive_when_idle.load(Ordering::Acquire)
    }

    /// Returns the monotonic source generation counter incremented on each
    /// [`PipelineController::switch_source`] call.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
        self.inner.source_generation.load(Ordering::Acquire)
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
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert!(controller.list_sources()?.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError> {
        let factory = self
            .inner
            .source_factory
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        match factory {
            Some(f) => f.list_sources(),
            None => Ok(Vec::new()),
        }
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
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeSourceFactory,
    /// };
    ///
    /// let factory = Arc::new(FakeSourceFactory::new());
    /// factory.register_empty("cam1", "Second Camera");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "cam0".into(),
    ///         description: "First Camera".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_source_factory(factory);
    /// let info = controller.switch_source(Some("cam1"))?;
    /// assert_eq!(info.name, "cam1");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn switch_source(&self, target: Option<&str>) -> Result<SourceInfo, SourceError> {
        let factory = self.source_factory()?;

        if let Some(name) = target {
            let current = self.status().source;
            let selected =
                self.has_pending_source() || self.inner.source_live.load(Ordering::Acquire);
            if selected && current.name == name {
                debug!(source = %name, "video source is already selected");
                return Ok(current);
            }
        }

        if self.is_stopped() {
            let info = describe_source(factory.as_ref(), target)?;
            self.select_source(&info);
            info!(source = %info.name, "recorded the video source to open when the camera starts");
            return Ok(info);
        }
        self.open_source(factory.as_ref(), target)
    }

    fn source_factory(&self) -> Result<Arc<dyn SourceFactory>, SourceError> {
        self.inner
            .source_factory
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| {
                SourceError::Backend("runtime source switching is not configured".into())
            })
    }

    /// Opens `target` and queues it for the pipeline loop.
    fn open_source(
        &self,
        factory: &dyn SourceFactory,
        target: Option<&str>,
    ) -> Result<SourceInfo, SourceError> {
        let next_gen = self.inner.source_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let stop_ctrl = self.clone();
        let should_stop = Box::new(move || {
            stop_ctrl.is_shutdown_requested() || stop_ctrl.source_generation() != next_gen
        });

        let source = factory.open_source(target, should_stop)?;
        let info = source.info();

        {
            let mut pending = self
                .inner
                .pending_source
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *pending = Some(source);
            self.inner.source_condvar.notify_all();
        }

        self.select_source(&info);
        info!(source = %info.name, "queued runtime video source switch");
        Ok(info)
    }

    /// Records `info` as the source to read and publishes it in the status.
    fn select_source(&self, info: &SourceInfo) {
        *lock(&self.inner.selected_source) = Some(info.name.clone());
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            status.source = info.clone();
            status.clone()
        };
        self.notify(&snapshot);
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
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeSourceFactory,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "none".into(),
    ///         description: "None".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_source_factory(Arc::new(FakeSourceFactory::new()));
    /// let device = controller.import_video(Path::new("/tmp/sample.webm"), true)?;
    /// assert!(device.is_imported_video);
    /// assert_eq!(controller.status().source.name, device.name);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn import_video(
        &self,
        path: &Path,
        select: bool,
    ) -> Result<VideoDeviceDescriptor, SourceError> {
        let factory = self
            .inner
            .source_factory
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| SourceError::Backend("video import is not configured".into()))?;

        let device = factory.import_video(path)?;
        if select {
            let _ = self.switch_source(Some(&device.name))?;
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
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeSourceFactory,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "none".into(),
    ///         description: "None".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_source_factory(Arc::new(FakeSourceFactory::new()));
    /// let device = controller.import_video(Path::new("/tmp/sample.webm"), false)?;
    /// controller.remove_video(&device.name)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn remove_video(&self, name: &str) -> Result<(), SourceError> {
        let factory = self
            .inner
            .source_factory
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| SourceError::Backend("video import is not configured".into()))?;
        factory.remove_video(name)
    }

    /// Returns the selectable models and the model jobs, or an empty snapshot
    /// when no [`ModelControl`] is attached.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, ModelsSnapshot, PipelineController, SinkInfo, SourceInfo,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
    ///     EffectConfig, EffectRegistry, JobResult, ModelId, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let control = Arc::new(FakeModelControl::new());
    /// control.register_constant("b", "Depth Pro 2 B", "97M", 3.0);
    /// control.set_sink(Arc::new(controller.clone()));
    /// controller.set_model_control(control);
    ///
    /// let queued = controller.select_model(&ModelId::new("b"))?;
    /// assert_eq!(queued.job.result, Some(JobResult::Done));
    /// assert_eq!(controller.status().active_model, Some(ModelId::new("b")));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn select_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        self.model_control()?.select_model(id)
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
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, ModelControlError, PipelineController, SinkInfo, SourceInfo,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
    ///     SourceInfo, testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_model_control(Arc::new(FakeModelControl::new()));
    /// assert_eq!(
    ///     controller.remove_model(&ModelId::new("x")),
    ///     Err(ModelControlError::UnknownModel(ModelId::new("x")))
    /// );
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn remove_model(&self, id: &ModelId) -> Result<(), ModelControlError> {
        self.model_control()?.remove_model(id)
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
    ///     EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let control = Arc::new(FakeModelControl::new());
    /// control.set_manual(true);
    /// controller.set_model_control(control);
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
    ///     SourceInfo, testing::FakeModelControl,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.set_model_control(Arc::new(FakeModelControl::new()));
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
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or(ModelControlError::NotConfigured)
    }

    /// Returns a downsampled RGBA8 [`PreviewFrame`] of the most recently
    /// published output frame, or `Ok(None)` before the first frame is
    /// processed.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError`] if `max_width` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// assert_eq!(controller.preview_frame(240)?, None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn preview_frame(&self, max_width: u32) -> Result<Option<PreviewFrame>, FrameError> {
        let latest = self
            .inner
            .latest_output
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        match latest {
            Some(frame) => Ok(Some(downsample_preview(&frame, max_width)?)),
            None => Ok(None),
        }
    }

    /// Attaches a [`StateObserver`] that receives updated [`PipelineStatus`]
    /// snapshots.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, PipelineController, PipelineStatus, SinkInfo, SourceInfo,
    ///     StateObserver,
    /// };
    ///
    /// struct NoopObserver;
    /// impl StateObserver for NoopObserver {
    ///     fn on_status_changed(&self, _status: &PipelineStatus) {}
    /// }
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "cam0".into(),
    ///         description: "Camera".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "dp2".into(),
    ///         description: "Depth".into(),
    ///     },
    /// )?;
    /// controller.set_observer(Arc::new(NoopObserver));
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_observer(&self, observer: Arc<dyn StateObserver>) {
        let mut guard = self
            .inner
            .observer
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(observer);
    }

    /// Returns a snapshot of the current pipeline status.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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

    /// Lists all effects registered in the pipeline's [`EffectRegistry`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
        // An installed model is never removed, so the effect can still run
        // when `change_output` applies the request.
        if !lock(&self.inner.output).can_run(&built) {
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
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.request_depth_reset();
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn request_depth_reset(&self) {
        self.inner.reset_depth.store(true, Ordering::Release);
    }

    /// Attaches the [`OutputDevice`] that [`PipelineController::stop`] closes
    /// and [`PipelineController::start`] enables again.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{
    ///     DeferredVideoSink, EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::SpyVideoSink,
    /// };
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let sink = DeferredVideoSink::new(controller.status().sink, || {
    ///     Ok(SpyVideoSink::new("out", "Out"))
    /// });
    /// controller.set_output_device(sink.device());
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn set_output_device(&self, device: Arc<dyn OutputDevice>) {
        *self
            .inner
            .output_device
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(device);
    }

    /// Stops the camera: the pipeline releases the input source, the virtual
    /// camera is closed, and the preview is cleared. The effect, the model and
    /// the selected source are kept for [`PipelineController::start`].
    /// Stopping a stopped camera changes nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.stop();
    /// assert!(controller.status().stopped);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn stop(&self) {
        if !self.set_stopped(true) {
            return;
        }
        // Make a source that is waiting for a frame return at once.
        self.inner.source_generation.fetch_add(1, Ordering::AcqRel);
        drop(self.take_pending_source());
        if let Some(device) = self.output_device() {
            device.set_enabled(false);
        }
        *self
            .inner
            .latest_output
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        info!("stopped the camera");
    }

    /// Starts a stopped camera: the selected source is opened again, and the
    /// virtual camera appears with the next frame. Starting a running camera
    /// changes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the selected source cannot be opened. The
    /// camera is started regardless, and a source can be chosen with
    /// [`PipelineController::switch_source`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// controller.stop();
    /// controller.start()?;
    /// assert!(!controller.status().stopped);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn start(&self) -> Result<(), SourceError> {
        if !self.set_stopped(false) {
            return Ok(());
        }
        if let Some(device) = self.output_device() {
            device.set_enabled(true);
        }
        info!("started the camera");
        let Some(selected) = lock(&self.inner.selected_source).clone() else {
            return Ok(());
        };
        let factory = self.source_factory()?;
        self.open_source(factory.as_ref(), Some(&selected))?;
        Ok(())
    }

    /// Returns whether the camera is stopped.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
        self.inner.stopped.load(Ordering::Acquire)
    }

    /// Sets the stopped flag, wakes a pipeline waiting for it, and returns
    /// whether the flag changed.
    fn set_stopped(&self, stopped: bool) -> bool {
        {
            let _guard = lock(&self.inner.pending_source);
            if self.inner.stopped.swap(stopped, Ordering::AcqRel) == stopped {
                return false;
            }
            self.inner.source_condvar.notify_all();
        }
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            status.stopped = stopped;
            status.current_fps = None;
            status.clone()
        };
        self.notify(&snapshot);
        true
    }

    fn output_device(&self) -> Option<Arc<dyn OutputDevice>> {
        self.inner
            .output_device
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Waits while the camera is stopped. Returns `false` if shutdown was
    /// requested meanwhile.
    pub(crate) fn wait_while_stopped(&self) -> bool {
        let mut guard = lock(&self.inner.pending_source);
        while self.is_stopped() && !self.is_shutdown_requested() {
            guard = self
                .inner
                .source_condvar
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        !self.is_shutdown_requested()
    }

    /// Requests that the pipeline stop cleanly after the current frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
        self.inner.shutdown.store(true, Ordering::Release);
        self.inner.source_condvar.notify_all();
    }

    /// Returns `true` once [`PipelineController::request_shutdown`] has been
    /// called.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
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
        self.inner.shutdown.load(Ordering::Acquire)
    }

    pub(crate) fn has_pending_source(&self) -> bool {
        self.inner
            .pending_source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    pub(crate) fn take_pending_source(&self) -> Option<Box<dyn VideoSource>> {
        self.inner
            .pending_source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    pub(crate) fn wait_for_source_or_shutdown(&self) -> bool {
        let mut guard = self
            .inner
            .pending_source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.is_none() && !self.is_shutdown_requested() {
            guard = self
                .inner
                .source_condvar
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.is_some() && !self.is_shutdown_requested()
    }

    pub(crate) fn take_pending_estimator(&self) -> Option<Box<dyn DepthEstimator>> {
        lock(&self.inner.output).pending_estimator.take()
    }

    /// Records whether [`crate::DynamicVideoSource`] is reading from the
    /// source in [`PipelineStatus::source`].
    pub(crate) fn set_source_live(&self, live: bool) {
        self.inner.source_live.store(live, Ordering::Release);
    }

    fn output_effect(&self) -> Option<Arc<dyn FrameEffect>> {
        lock(&self.inner.output)
            .output
            .as_ref()
            .map(|output| Arc::clone(&output.effect))
    }

    /// Applies `change` to the output state, cuts over to the requested effect
    /// if it can now run, and notifies the observer if the status changed.
    fn change_output(&self, change: impl FnOnce(&mut OutputState)) {
        let snapshot = {
            let mut output = lock(&self.inner.output);
            change(&mut output);
            output.reconcile();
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
    }

    fn take_depth_reset(&self) -> bool {
        self.inner.reset_depth.swap(false, Ordering::AcqRel)
    }

    fn set_running(&self, running: bool) {
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            status.running = running;
            if !running {
                status.current_fps = None;
            }
            status.clone()
        };
        self.notify(&snapshot);
    }

    /// Records that the stream of frames reaching the pipeline has been
    /// interrupted, because the source went idle or was replaced. The next
    /// frame starts a new frame-rate measurement.
    pub(crate) fn interrupt_frame_stream(&self) {
        self.inner.frame_epoch.fetch_add(1, Ordering::AcqRel);
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if status.current_fps.is_none() {
                return;
            }
            status.current_fps = None;
            status.clone()
        };
        self.notify(&snapshot);
    }

    fn frame_epoch(&self) -> u64 {
        self.inner.frame_epoch.load(Ordering::Acquire)
    }

    fn record_frame(
        &self,
        output: VideoFrame,
        fps: Option<f64>,
        inference_ms: Option<f64>,
        effect_ms: f64,
        focal_length_px: Option<f32>,
    ) {
        let dimensions = output.dimensions();
        {
            let mut latest = self
                .inner
                .latest_output
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // `stop` sets the flag before it clears the preview under this
            // lock, so a frame that finishes during `stop` cannot put the
            // preview back.
            if self.is_stopped() {
                return;
            }
            *latest = Some(Arc::new(output));
        }

        let (snapshot, dimensions_changed) = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let changed =
                status.frame_dimensions != Some(dimensions) || status.frame_error.is_some();
            status.frame_error = None;
            status.frames_processed += 1;
            if let Some(sample_fps) = fps {
                status.current_fps = Some(match status.current_fps {
                    Some(prev) => prev * 0.65 + sample_fps * 0.35,
                    None => sample_fps,
                });
            }
            status.last_inference_ms = inference_ms;
            status.last_effect_ms = Some(effect_ms);
            status.last_focal_length_px = focal_length_px;
            status.frame_dimensions = Some(dimensions);
            (status.clone(), changed)
        };

        if dimensions_changed {
            self.notify(&snapshot);
        }
    }

    /// Records why a frame was dropped and returns whether the reason differs
    /// from the previous frame's.
    fn record_frame_error(&self, error: String) -> bool {
        let snapshot = {
            let mut status = self
                .inner
                .status
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if status.frame_error.as_ref() == Some(&error) {
                return false;
            }
            status.frame_error = Some(error);
            status.clone()
        };
        self.notify(&snapshot);
        true
    }

    fn notify(&self, snapshot: &PipelineStatus) {
        let observer = self
            .inner
            .observer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(observer) = observer {
            observer.on_status_changed(snapshot);
        }
    }
}

impl EstimatorSink for PipelineController {
    fn install_estimator(&self, id: ModelId, estimator: Box<dyn DepthEstimator>) {
        info!(model = %id, "installed Depth Pro 2 model");
        self.change_output(|state| {
            state.pending_estimator = Some(estimator);
            state.depth = DepthSupply::Models(Some(id));
        });
    }
}

/// Result of processing one step in [`Pipeline::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// One frame was read, processed, and published.
    Processed,
    /// One frame was read and dropped, because no effect can produce output
    /// yet, or because depth estimation or the effect failed for it.
    Dropped,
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
    depth_was_skipped: bool,
    last_frame: Option<FrameTiming>,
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
    D: DepthEstimator,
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
    ///     dp2_core::VideoSource::info(&source),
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
    pub const fn new(
        source: S,
        sink: K,
        estimator: D,
        clock: C,
        controller: PipelineController,
    ) -> Self {
        Self {
            source,
            sink,
            estimator,
            clock,
            controller,
            depth_was_skipped: false,
            last_frame: None,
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
    ///     dp2_core::VideoSource::info(&source),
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
    ///     dp2_core::VideoSource::info(&source),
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
    ///     dp2_core::VideoSource::info(&source),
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

        let Some(frame) = self.source.next_frame()? else {
            return Ok(StepOutcome::EndOfStream);
        };
        let epoch = self.controller.frame_epoch();

        let _span = info_span!(
            "process_frame",
            sequence = frame.sequence(),
            width = frame.dimensions().width(),
            height = frame.dimensions().height()
        )
        .entered();

        let Some(effect) = self.controller.output_effect() else {
            debug!("no effect can produce output yet; dropping the frame");
            return Ok(StepOutcome::Dropped);
        };
        let needs_reset = self.controller.take_depth_reset();

        let (depth, inference_ms, focal_length_px) = if effect.requires_depth() {
            if needs_reset || self.depth_was_skipped {
                debug!("resetting depth estimator temporal state");
                self.estimator.reset();
                self.depth_was_skipped = false;
            }

            let t0 = self.clock.now();
            let depth_map = match self.estimator.estimate(&frame) {
                Ok(depth_map) => depth_map,
                Err(err) => return Ok(self.drop_frame(&err)),
            };
            let elapsed_ms = self.clock.now().saturating_sub(t0).as_secs_f64() * 1_000.0;
            let focal = depth_map.focal_length_px();
            (Some(depth_map), Some(elapsed_ms), Some(focal))
        } else {
            self.depth_was_skipped = true;
            if needs_reset {
                self.estimator.reset();
            }
            (None, None, None)
        };

        let t0 = self.clock.now();
        let output = match effect.apply(&frame, depth.as_ref()) {
            Ok(output) => output,
            Err(err) => return Ok(self.drop_frame(&err)),
        };
        let now = self.clock.now();
        let effect_ms = now.saturating_sub(t0).as_secs_f64() * 1_000.0;

        let fps = match self.last_frame {
            Some(prev) if prev.epoch == epoch => {
                let dt = now.saturating_sub(prev.published_at).as_secs_f64();
                (dt > 0.0).then_some(1.0 / dt)
            }
            _ => {
                let total_ms = inference_ms.unwrap_or(0.0) + effect_ms;
                (total_ms > 0.0).then_some(1_000.0 / total_ms)
            }
        };
        self.last_frame = Some(FrameTiming {
            epoch,
            published_at: now,
        });

        if self.controller.is_stopped() {
            debug!("the camera stopped while the frame was processed; dropping it");
            return Ok(StepOutcome::Dropped);
        }
        self.sink.publish_frame(&output)?;
        self.controller
            .record_frame(output, fps, inference_ms, effect_ms, focal_length_px);

        Ok(StepOutcome::Processed)
    }

    /// Drops a frame that could not be processed. The depth estimator's
    /// temporal state is reset before the next frame, because it no longer
    /// matches the frames that were published.
    fn drop_frame(&mut self, err: &dyn std::fmt::Display) -> StepOutcome {
        self.depth_was_skipped = true;
        let message = err.to_string();
        if self.controller.record_frame_error(message.clone()) {
            warn!(error = %message, "dropping frames that could not be processed");
        }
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
    ///     EffectConfig, EffectRegistry, Pipeline, PipelineController, SystemClock,
    ///     testing::{FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
    /// };
    ///
    /// let source = FakeVideoSource::empty("in", "Input");
    /// let sink = SpyVideoSink::new("out", "Output");
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::default(),
    ///     dp2_core::VideoSource::info(&source),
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
    /// assert!(!final_status.running);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(&mut self) -> Result<PipelineStatus, PipelineError> {
        self.controller.set_running(true);
        let result = loop {
            match self.step() {
                Ok(StepOutcome::Processed | StepOutcome::Dropped) => {}
                Ok(StepOutcome::EndOfStream | StepOutcome::Shutdown) => {
                    break Ok(());
                }
                Err(err) => break Err(err),
            }
        };
        self.controller.set_running(false);
        result?;
        Ok(self.controller.status())
    }
}

/// Looks up the description of `target`, or of the first source when
/// `target` is `None`, without opening it.
fn describe_source(
    factory: &dyn SourceFactory,
    target: Option<&str>,
) -> Result<SourceInfo, SourceError> {
    let sources = factory.list_sources()?;
    let found = match target {
        Some(name) => sources.into_iter().find(|source| source.name == name),
        None => sources.into_iter().next(),
    };
    found
        .map(|source| SourceInfo {
            name: source.name,
            description: source.description,
        })
        .ok_or_else(|| {
            SourceError::Backend(format!(
                "no video source named '{}'",
                target.unwrap_or("default")
            ))
        })
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{
        Colormap, DepthMapConfig, PixelFormat, VideoFrame,
        testing::{FakeClock, FakeDepthEstimator, FakeVideoSource, SpyObserver, SpyVideoSink},
    };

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

        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::DepthMap(DepthMapConfig {
                colormap: Colormap::Grayscale,
                min_depth_meters: Some(1.0),
                max_depth_meters: Some(4.0),
                invert: false,
            }),
            source.info(),
            sink.info(),
        )?;
        controller.set_observer(observer.clone());

        let mut pipeline = Pipeline::new(source, sink, estimator, clock, controller.clone());

        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        controller.set_effect(EffectConfig::Passthrough)?;
        assert_eq!(pipeline.step()?, StepOutcome::Processed);

        controller.set_effect(EffectConfig::DepthMap(DepthMapConfig {
            colormap: Colormap::Grayscale,
            min_depth_meters: Some(1.0),
            max_depth_meters: Some(4.0),
            invert: true,
        }))?;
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
                running: false,
                stopped: false,
                source: SourceInfo {
                    name: "cam0".into(),
                    description: "Test Camera".into(),
                },
                sink: SinkInfo {
                    name: "dp2-out".into(),
                    description: "Depth Camera".into(),
                },
                active_effect: EffectConfig::DepthMap(DepthMapConfig {
                    colormap: Colormap::Grayscale,
                    min_depth_meters: Some(1.0),
                    max_depth_meters: Some(4.0),
                    invert: true,
                }),
                output_effect: Some(EffectConfig::DepthMap(DepthMapConfig {
                    colormap: Colormap::Grayscale,
                    min_depth_meters: Some(1.0),
                    max_depth_meters: Some(4.0),
                    invert: true,
                })),
                active_model: None,
                frames_processed: 3,
                current_fps: Some(82.5),
                last_inference_ms: Some(5.0),
                last_effect_ms: Some(5.0),
                last_focal_length_px: Some(600.0),
                frame_dimensions: Some(Dimensions::new(2, 1)?),
                frame_error: None,
            }
        );
        assert_eq!(observer.snapshots().len(), 3);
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
                return Err(crate::DepthError::Inference("GPU reset".into()));
            }
            self.inner.estimate(frame)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }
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
                min_depth_meters: Some(1.0),
                max_depth_meters: Some(4.0),
                invert: false,
            }),
            source.info(),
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
    fn shutdown_stops_before_reading_next_frame() -> Result<(), Box<dyn std::error::Error>> {
        let source =
            FakeVideoSource::from_frames("cam0", "Test Camera", vec![test_frame(1, [1, 2, 3])?]);
        let sink = SpyVideoSink::new("dp2-out", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            source.info(),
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
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SourceInfo {
                name: "in".into(),
                description: "In".into(),
            },
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )?;
        let observer = Arc::new(SpyObserver::new());
        controller.set_observer(observer.clone());

        let applied = controller.set_effect(EffectConfig::Passthrough)?;

        assert_eq!(
            (applied, observer.snapshots()),
            (EffectConfig::Passthrough, Vec::new())
        );
        Ok(())
    }

    #[test]
    fn invalid_effect_swap_preserves_existing_effect() -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SourceInfo {
                name: "in".into(),
                description: "In".into(),
            },
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )?;

        let err = controller.set_effect(EffectConfig::DepthMap(DepthMapConfig {
            min_depth_meters: Some(5.0),
            max_depth_meters: Some(1.0),
            ..DepthMapConfig::default()
        }));
        assert_matches!(err, Err(EffectError::Depth(_)));
        assert_eq!(controller.active_effect(), EffectConfig::Passthrough);
        Ok(())
    }
}
