// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    borrow::Borrow,
    path::Path,
    str::FromStr,
    sync::Arc,
    time::{Duration, Instant},
};

use derive_more::{Display, From, Into};
use serde::{Deserialize, Serialize};

use crate::{
    ActiveModel, CaptureFormat, ChangeSubscription, DepthError, DepthMap, Dimensions, ErrorCause,
    ExecutionProvider, FrameRate, JobEnd, JobHandle, JobId, ModelControlError, ModelsSnapshot,
    SinkError, SourceError, SourceStop, VideoFrame,
};

/// Stable string identifier for a Depth Pro 2 model variant (for example `"s"`
/// or `"b"`).
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Serialize, Deserialize,
)]
pub struct ModelId(String);

impl AsRef<str> for ModelId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl ModelId {
    /// Creates a model identifier from any string-like value.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    ///
    /// let id = ModelId::new("s-stream4");
    /// assert_eq!(id.as_str(), "s-stream4");
    /// ```
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the identifier as a string slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    ///
    /// let id = ModelId::new("b");
    /// assert_eq!(id.as_str(), "b");
    /// ```
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Size tier of a Depth Pro 2 model variant, ordered from smallest to largest.
/// Models that do not follow the Depth Pro 2 naming convention are
/// [`ModelTier::Custom`] and sort last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Depth Pro 2 S, about 24M parameters.
    Small,
    /// Depth Pro 2 B, about 97M parameters.
    Base,
    /// Depth Pro 2 L, about 334M parameters.
    Large,
    /// Depth Pro 2 H+, about 872M parameters.
    Huge,
    /// A model whose size is unknown.
    Custom,
}

/// Static metadata describing a selectable Depth Pro 2 model variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    /// Machine-readable identifier passed to model-switching APIs.
    pub id: ModelId,
    /// Human-readable display name.
    pub name: String,
    /// Short summary of speed, resolution, and streaming properties.
    pub description: String,
    /// Approximate parameter count (for example `"24M"` or `"97M"`), or
    /// `"Custom"` for a model of unknown size.
    pub size_label: String,
    /// Size tier of the model.
    pub tier: ModelTier,
    /// Whether the model keeps temporal state between frames (the `stream4`
    /// exports).
    pub streaming: bool,
    /// Whether the weights are on disk.
    pub state: ModelState,
    /// The unfinished job that selects this model, if there is one.
    pub job_id: Option<JobId>,
    /// How the most recent job for this model ended. Like the `Result` of a
    /// systemd unit, it stays until the next job for the model ends, so a
    /// client that was not following the job can still learn its outcome.
    pub last_job: Option<ModelJobOutcome>,
    /// Whether [`ModelControl::remove_model`] can remove the model now: it is
    /// downloaded into the model cache, is not active, and has no unfinished
    /// job.
    pub removable: bool,
}

/// How a job ended for one model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelJobOutcome {
    /// The job, so a client can match the outcome to a job that it started.
    pub job_id: JobId,
    /// What the job did with the model.
    pub outcome: ModelOutcome,
}

/// What one job did with one model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelOutcome {
    /// A job that selected the model ended.
    Selection(JobEnd),
    /// A job that downloaded the model ended.
    Download(JobEnd),
    /// A refresh job checked the model.
    Refresh {
        /// What the refresh did with the model.
        status: ModelRefreshStatus,
        /// A warning or error about the model's refresh.
        message: Option<String>,
    },
}

/// Whether a model's weights are on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    /// The weights are on disk, so selecting the model only loads it.
    Local,
    /// Selecting the model downloads the weights first.
    Remote,
}

/// The non-empty PipeWire `node.name` that dp2 uses to target a source.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Display, Into, Serialize, Deserialize,
)]
#[serde(try_from = "String")]
pub struct SourceName(String);

impl SourceName {
    /// Creates a source name.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSourceName`] if the string is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceName;
    ///
    /// let name = SourceName::new("cam0")?;
    /// assert_eq!(name.as_str(), "cam0");
    /// # Ok::<(), dp2_core::InvalidSourceName>(())
    /// ```
    pub fn new(name: impl Into<String>) -> Result<Self, InvalidSourceName> {
        Self::try_from(name.into())
    }

    /// Returns the name as a string slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceName;
    ///
    /// assert_eq!(SourceName::new("cam0")?.as_str(), "cam0");
    /// # Ok::<(), dp2_core::InvalidSourceName>(())
    /// ```
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for SourceName {
    type Error = InvalidSourceName;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        if name.is_empty() {
            return Err(InvalidSourceName);
        }
        Ok(Self(name))
    }
}

impl FromStr for SourceName {
    type Err = InvalidSourceName;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::new(name)
    }
}

/// An empty source name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a source name must not be empty")]
pub struct InvalidSourceName;

impl AsRef<str> for SourceName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for SourceName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

/// Identifying metadata for an input video source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceInfo {
    /// The name that dp2 uses to target the source.
    pub name: SourceName,
    /// Human-readable description.
    pub description: String,
}

/// Discovered PipeWire video source device or imported looping video device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoDeviceDescriptor {
    /// The name that dp2 uses to target the device.
    pub name: SourceName,
    /// Human-readable label shown in UI menus.
    pub description: String,
    /// What kind of source the device is.
    pub kind: SourceKind,
}

/// Which video source to open.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Display)]
pub enum SourceTarget {
    /// The camera that the media session chooses as its default.
    #[display("the default camera")]
    Default,
    /// The source with this PipeWire `node.name`, serial or object ID.
    Named(SourceName),
}

impl SourceTarget {
    /// Targets the source called `name`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSourceName`] if the name is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceName, SourceTarget};
    ///
    /// assert_eq!(
    ///     SourceTarget::named("cam0")?,
    ///     SourceTarget::Named(SourceName::new("cam0")?)
    /// );
    /// # Ok::<(), dp2_core::InvalidSourceName>(())
    /// ```
    pub fn named(name: impl Into<String>) -> Result<Self, InvalidSourceName> {
        SourceName::new(name).map(Self::Named)
    }

    /// The name of the targeted source, or `None` for the default camera.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceName, SourceTarget};
    ///
    /// assert_eq!(
    ///     SourceTarget::named("cam0")?.name(),
    ///     Some(&SourceName::new("cam0")?)
    /// );
    /// assert_eq!(SourceTarget::Default.name(), None);
    /// # Ok::<(), dp2_core::InvalidSourceName>(())
    /// ```
    #[must_use]
    pub fn name(&self) -> Option<&SourceName> {
        match self {
            Self::Default => None,
            Self::Named(name) => Some(name),
        }
    }
}

impl From<Option<SourceName>> for SourceTarget {
    /// Targets the named source, or the default camera when `name` is `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceName, SourceTarget};
    ///
    /// assert_eq!(
    ///     SourceTarget::from(Some(SourceName::new("cam0")?)),
    ///     SourceTarget::named("cam0")?
    /// );
    /// # Ok::<(), dp2_core::InvalidSourceName>(())
    /// ```
    fn from(name: Option<SourceName>) -> Self {
        name.map_or(Self::Default, Self::Named)
    }
}

/// What kind of source a [`VideoDeviceDescriptor`] describes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// A camera or another video source in the PipeWire graph.
    Camera,
    /// A video file that dp2 imported and publishes in a loop.
    ImportedVideo {
        /// The imported file.
        path: std::path::PathBuf,
    },
}

/// Identifying metadata for an output video sink.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinkInfo {
    /// Machine-readable device or node name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
}

/// Supplies decoded input video frames to the pipeline.
pub trait VideoSource: Send {
    /// Returns identifying metadata if a source is selected.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{SourceInfo, VideoSource};
    ///
    /// fn describe(source: &dyn VideoSource) -> Option<SourceInfo> {
    ///     source.info()
    /// }
    /// ```
    fn info(&self) -> Option<SourceInfo>;

    /// Returns the next available video frame, or `Ok(None)` when the source
    /// reaches end-of-stream.
    ///
    /// # Errors
    ///
    /// Returns a [`SourceError`] if the underlying capture stream fails.
    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError>;

    /// Returns the nominal rate of the frames that
    /// [`VideoSource::next_frame`] returns, once the source knows it. A
    /// camera's rate is known once its format is negotiated, and a camera
    /// with a variable rate has none.
    fn frame_rate(&self) -> Option<FrameRate>;

    /// Returns the format in which the source receives its frames, once the
    /// source knows it, such as a camera's negotiated format. A source that
    /// does not capture frames has none.
    fn capture_format(&self) -> Option<CaptureFormat> {
        None
    }
}

/// Publishes processed video frames to downstream consumers.
pub trait VideoSink: Send {
    /// Returns identifying metadata for this video sink.
    fn info(&self) -> SinkInfo;

    /// Publishes a single processed frame.
    ///
    /// # Errors
    ///
    /// Returns a [`SinkError`] if the underlying output stream fails.
    fn publish_frame(&mut self, frame: &VideoFrame) -> Result<(), SinkError>;

    /// Forgets the frame that the sink would send again to a consumer that
    /// starts reading. The pipeline asks for this when the camera goes on
    /// standby, so a
    /// consumer that wakes the camera does not first receive a frame from
    /// before the standby. A sink that keeps no frame does nothing.
    fn forget_frame(&mut self) {}
}

/// Opens and closes the device behind a [`VideoSink`] at another thread's
/// request.
pub trait OutputDevice: Send + Sync {
    /// Lets the sink create the device again for the next frame.
    fn enable(&self);

    /// Closes the device and keeps it closed until [`OutputDevice::enable`].
    fn disable(&self);

    /// Keeps the device open while the camera is on standby, and makes its
    /// sink forget the frame that it would send again.
    fn stand_by(&self);
}

/// Estimates metric depth from decoded video frames.
pub trait DepthEstimator: Send {
    /// Estimates a [`DepthMap`] matching the dimensions of `frame`.
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] if inference fails.
    fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError>;

    /// Resets any temporal state kept between consecutive video frames.
    fn reset(&mut self);

    /// Frees what the estimator can load again, such as the process that
    /// runs its model. The next [`DepthEstimator::estimate`] loads it again.
    /// The daemon asks for this once the camera has published no frames for
    /// some time. An estimator with nothing to free does nothing.
    fn release(&mut self) {}
}

/// Discovers, opens, and imports video sources at runtime.
pub trait SourceFactory: Send + Sync {
    /// Lists currently available camera devices and imported looping videos.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if device discovery fails.
    fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError>;

    /// Returns a subscription that wakes when a source appears or disappears,
    /// so [`SourceFactory::list_sources`] may return a different list.
    fn subscribe(&self) -> ChangeSubscription;

    /// Opens a [`VideoSource`] reading from `target`.
    ///
    /// The pipeline requests `stop` when it replaces the source, stops the
    /// camera or shuts down. The source then returns `Ok(None)` from
    /// [`VideoSource::next_frame`], even while it is waiting for a frame.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the source cannot be opened.
    fn open_source(
        &self,
        target: &SourceTarget,
        stop: SourceStop,
    ) -> Result<Box<dyn VideoSource>, SourceError>;

    /// Imports a video file and exposes it as a looping PipeWire video device.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if the video file cannot be decoded or
    /// published.
    fn import_video(&self, path: &Path) -> Result<VideoDeviceDescriptor, SourceError>;

    /// Stops and removes a previously imported looping video device by name.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if no imported video device with `name` exists.
    fn remove_video(&self, name: &SourceName) -> Result<(), SourceError>;
}

/// Outcome of refreshing one cached model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRefreshStatus {
    /// A newer version was downloaded and installed.
    Updated,
    /// The cached file already matches the remote version.
    UpToDate,
    /// The refresh failed and the previously cached file remains in use.
    FallbackCached,
    /// The refresh failed and no usable cached file exists.
    Failed,
}

/// Result of refreshing one cached Depth Pro 2 model against its remote source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRefreshReport {
    /// Model identifier that was checked.
    pub id: ModelId,
    /// Outcome of the refresh.
    pub status: ModelRefreshStatus,
    /// Optional human-readable warning or error message (for example when
    /// falling back to a cached version after `ENOSPC` or network loss).
    pub message: Option<String>,
}

/// Accepts model requests and reports model state. Implementations run the
/// requested work in the background, so every method returns without waiting
/// for downloads or model loads.
pub trait ModelControl: Send + Sync {
    /// Returns the current models and jobs.
    fn snapshot(&self) -> ModelsSnapshot;

    /// Returns a subscription that wakes whenever [`ModelControl::snapshot`]
    /// may have changed.
    fn subscribe(&self) -> ChangeSubscription;

    /// Requests that `id` becomes the active model and returns the job that
    /// makes it so, with a subscription to the job's later states.
    ///
    /// The request describes the desired state, so repeating it changes
    /// nothing. If a job is already switching to `id`, that job is returned.
    /// If `id` is already active, any job switching to another model is
    /// cancelled and the returned job is already finished. Otherwise any
    /// unfinished selection job is cancelled and a new job downloads `id` if
    /// necessary, loads it, and installs it.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if `id` is unknown or cannot be
    /// downloaded.
    fn select_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError>;

    /// Selects `id` without loading it, when its files are already local,
    /// and returns `None`. [`ModelControl::load_selected`] loads it later.
    /// A model that has to be downloaded first is selected as
    /// [`ModelControl::select_model`] does, and the method returns that job.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ModelControl::select_model`].
    fn select_model_on_demand(&self, id: &ModelId) -> Result<Option<JobHandle>, ModelControlError>;

    /// Loads the model that [`ModelControl::select_model_on_demand`]
    /// selected, unless a model has loaded or a job is loading one. The
    /// pipeline calls this for each frame that needs depth while no model is
    /// loaded, so the call has to be cheap. `frames` is the size of that
    /// frame, which lets the model load for frames of that shape at once.
    fn load_selected(&self, frames: Dimensions);

    /// Downloads `id` without changing the active model, and returns the job
    /// with a subscription to its later states. The model becomes active only
    /// if no model is active and none is being selected when the download
    /// finishes.
    ///
    /// If `id` is already downloaded, the returned job is already finished.
    /// If a job is already downloading or selecting `id`, that job is
    /// returned.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError`] if `id` is unknown, is a configured file,
    /// or cannot be downloaded because downloads are off.
    fn download_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError>;

    /// Returns the current state of the unfinished job `id` with a
    /// subscription to its later states.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError::NoSuchJob`] if no unfinished job has
    /// `id`.
    fn watch_job(&self, id: JobId) -> Result<JobHandle, ModelControlError>;

    /// Queues a job that refreshes every cached model from its remote source.
    /// Returns the job with a subscription to its later states.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError::RefreshDisabled`] when this controller
    /// cannot download models.
    fn refresh_models(&self) -> Result<JobHandle, ModelControlError>;

    /// Removes the downloaded copy of `id` from the model cache.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError::NotRemovable`] for a model that is not
    /// downloaded into the cache, [`ModelControlError::ModelInUse`] for the
    /// active model or one with an unfinished job, and
    /// [`ModelControlError::RemoveFailed`] if its files cannot be removed.
    fn remove_model(&self, id: &ModelId) -> Result<(), ModelControlError>;

    /// Cancels an unfinished job.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError::NoSuchJob`] if no unfinished job has
    /// `id`.
    fn cancel_job(&self, id: JobId) -> Result<(), ModelControlError>;

    /// Allows or forbids model downloads and saves the choice. Forbidding
    /// them cancels the unfinished jobs that download.
    ///
    /// # Errors
    ///
    /// Returns [`ModelControlError::DownloadsLocked`] when downloads are
    /// [`crate::DownloadPolicy::Locked`] and `allowed` is true, and
    /// [`ModelControlError::SettingsNotSaved`] when the choice cannot be
    /// saved. In both cases the policy is unchanged.
    fn set_downloads_allowed(&self, allowed: bool) -> Result<(), ModelControlError>;
}

/// The user's settings that the daemon keeps across restarts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserSettings {
    /// Whether model downloads are allowed.
    pub downloads_allowed: bool,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            downloads_allowed: true,
        }
    }
}

/// Saves [`UserSettings`] so they survive a restart of the daemon.
pub trait SettingsStore: Send + Sync {
    /// Saves `settings`, replacing any saved before.
    ///
    /// # Errors
    ///
    /// Returns the store's own error, as an [`ErrorCause`], if the settings
    /// cannot be saved.
    fn save(&self, settings: &UserSettings) -> Result<(), ErrorCause>;
}

/// Gives the model manager recent frames from the current input, which it
/// calibrates and validates model variants on.
pub trait InputFrames: Send + Sync {
    /// The most recent frame from the open input, or `None` while no input is
    /// open or none has delivered a frame.
    fn latest_input(&self) -> Option<Arc<VideoFrame>>;

    /// Returns a subscription that wakes whenever the input may have
    /// delivered a frame.
    fn input_changes(&self) -> ChangeSubscription;
}

/// Receives a loaded depth estimator and makes it active before the next
/// frame.
pub trait EstimatorSink: Send + Sync {
    /// Queues `estimator` for activation and records `model` as the active
    /// model.
    fn install_estimator(&self, model: ActiveModel, estimator: Box<dyn DepthEstimator>);

    /// Records that the active model `model` now runs on `provider`, as when
    /// its inference process falls back to another execution provider. A
    /// model that is no longer active stays unchanged.
    fn set_execution_provider(&self, model: &ModelId, provider: ExecutionProvider);

    /// Records the model that loads when a frame first needs depth, which
    /// becomes the active model without an execution provider. `None`
    /// withdraws such a selection, as when the load failed. A model that has
    /// loaded stays the active model in both cases.
    fn set_selected_model(&self, model: Option<ModelId>);
}

/// Monotonic clock abstraction for deterministic latency measurement in unit
/// tests.
pub trait Clock: Send + Sync {
    /// Returns elapsed monotonic time since an arbitrary fixed epoch.
    fn now(&self) -> Duration;
}

/// Production [`Clock`] backed by [`std::time::Instant`].
#[derive(Debug, Clone)]
pub struct SystemClock {
    origin: Instant,
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemClock {
    /// Creates a new monotonic clock anchored at the current instant.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Clock, SystemClock};
    ///
    /// let clock = SystemClock::new();
    /// let t0 = clock.now();
    /// let t1 = clock.now();
    /// assert!(t1 >= t0);
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::SourceName;

    #[test]
    fn deserialising_a_source_name_requires_a_name() -> Result<(), Box<dyn std::error::Error>> {
        assert!(serde_json::from_str::<SourceName>(r#""""#).is_err());
        assert_eq!(SourceName::new(""), Err(super::InvalidSourceName));

        let name = SourceName::new("cam0")?;
        assert_eq!(
            (
                serde_json::from_str::<SourceName>(r#""cam0""#)?,
                serde_json::to_value(&name)?
            ),
            (name, serde_json::json!("cam0"))
        );
        Ok(())
    }
}
