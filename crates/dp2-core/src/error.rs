// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, path::PathBuf, sync::Arc};

use thiserror::Error;

use crate::{EffectId, JobId, ModelId, SourceName};

/// The underlying error of a failure that an adapter reports through a
/// dp2-core error. dp2-core cannot name the adapters' error types, so it keeps
/// the error behind a trait object. [`ErrorCause::downcast_ref`] recovers the
/// concrete type.
///
/// Two causes are equal when they are the same error, which keeps the error
/// enums that contain a cause comparable.
#[derive(Debug, Clone)]
pub struct ErrorCause(Arc<dyn std::error::Error + Send + Sync + 'static>);

impl ErrorCause {
    /// Wraps `error`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ErrorCause;
    ///
    /// let cause = ErrorCause::new(std::io::Error::other("disk on fire"));
    /// assert_eq!(cause.to_string(), "disk on fire");
    /// ```
    pub fn new(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self(Arc::new(error))
    }

    /// Returns the underlying error if it is a `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::io;
    ///
    /// use dp2_core::ErrorCause;
    ///
    /// let cause = ErrorCause::new(io::Error::from(io::ErrorKind::PermissionDenied));
    /// assert_eq!(
    ///     cause.downcast_ref::<io::Error>().map(io::Error::kind),
    ///     Some(io::ErrorKind::PermissionDenied)
    /// );
    /// ```
    #[must_use]
    pub fn downcast_ref<T: std::error::Error + 'static>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

impl fmt::Display for ErrorCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for ErrorCause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

impl PartialEq for ErrorCause {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ErrorCause {}

/// Errors returned when constructing or converting video frames.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FrameError {
    /// Width or height was zero.
    #[error("frame dimensions must be non-zero, got {width}x{height}")]
    ZeroDimension {
        /// Requested frame width in pixels.
        width: u32,
        /// Requested frame height in pixels.
        height: u32,
    },

    /// Row stride is smaller than the minimum packed row size.
    #[error("row stride {stride} is smaller than minimum {min_stride} bytes")]
    StrideTooSmall {
        /// Provided row stride in bytes.
        stride: usize,
        /// Minimum valid stride for the frame width and pixel format.
        min_stride: usize,
    },

    /// Pixel buffer length is smaller than required for the dimensions and
    /// stride.
    #[error("frame buffer length {actual} is smaller than required {expected} bytes")]
    BufferTooSmall {
        /// Actual length of the provided byte buffer.
        actual: usize,
        /// Minimum required byte length.
        expected: usize,
    },

    /// The device that keeps a frame's pixels could not copy them into
    /// host memory.
    #[error("could not download the frame from its device")]
    DownloadFailed(#[source] ErrorCause),
}

/// Errors returned by depth map construction or depth estimation.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DepthError {
    /// Depth value count does not match the frame dimensions.
    #[error("depth map length {actual} does not match expected pixel count {expected}")]
    LengthMismatch {
        /// Actual number of depth samples.
        actual: usize,
        /// Expected pixel count (`width * height`).
        expected: usize,
    },

    /// Focal length must be finite and strictly positive.
    #[error("focal length must be finite and positive, got {focal_length_px}")]
    InvalidFocalLength {
        /// Invalid focal length value in pixels.
        focal_length_px: f32,
    },

    /// Depth range bounds are invalid.
    #[error("depth range [{min_meters}, {max_meters}] must be finite with 0 < min < max")]
    InvalidRange {
        /// Lower bound in metres.
        min_meters: f32,
        /// Upper bound in metres.
        max_meters: f32,
    },

    /// Inference backend failed to estimate depth for a frame.
    #[error("depth estimation failed: {0}")]
    Inference(#[source] ErrorCause),

    /// No depth model has been loaded yet.
    #[error("no Depth Pro 2 model is loaded")]
    NoModelLoaded,

    /// A model file could not be loaded.
    #[error("could not load the model '{}': {source}", path.display())]
    LoadFailed {
        /// The model file.
        path: PathBuf,
        /// Why it could not be loaded.
        #[source]
        source: ErrorCause,
    },

    /// The input frame's pixels could not be read.
    #[error("could not read the input frame")]
    Frame(#[from] FrameError),

    /// The thread that ran the depth estimator stopped, because the
    /// estimator panicked.
    #[error("the depth estimator's thread stopped")]
    EstimatorStopped,
}

/// Errors returned when a model request cannot be queued.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ModelControlError {
    /// No model controller is attached to the pipeline.
    #[error("runtime model switching is not configured")]
    NotConfigured,

    /// The requested model is not in the catalogue.
    #[error("unknown Depth Pro 2 model '{0}'")]
    UnknownModel(ModelId),

    /// The model is not on disk and this controller cannot download it.
    #[error("model '{0}' is not downloaded and downloads are disabled")]
    DownloadDisabled(ModelId),

    /// The model is a file that the user configured, which dp2 does not
    /// download.
    #[error("model '{0}' is a configured file, which dp2 does not download")]
    NotDownloadable(ModelId),

    /// This controller cannot download models, so it cannot refresh them.
    #[error("model downloads are disabled, so models cannot be refreshed")]
    RefreshDisabled,

    /// No unfinished job has the given identifier.
    #[error("no unfinished model job with id {0}")]
    NoSuchJob(JobId),

    /// The task that runs model jobs has stopped.
    #[error("the model manager has stopped")]
    Stopped,

    /// The model is not a downloaded copy in the model cache.
    #[error("model '{0}' is not downloaded into the model cache, so it cannot be removed")]
    NotRemovable(ModelId),

    /// The model is active or has an unfinished job.
    #[error("model '{0}' is active or has an unfinished job, so it cannot be removed")]
    ModelInUse(ModelId),

    /// Downloads cannot be turned on, because the daemon was started with
    /// `--no-auto-download` or has no model cache.
    #[error("model downloads are turned off for this daemon and cannot be turned on")]
    DownloadsLocked,

    /// The changed setting could not be saved, so it was not changed.
    #[error("could not save the setting: {0}")]
    SettingsNotSaved(#[source] ErrorCause),

    /// Removing the model's files failed.
    #[error("could not remove model '{id}': {source}")]
    RemoveFailed {
        /// The model.
        id: ModelId,
        /// Why the files could not be removed.
        #[source]
        source: ErrorCause,
    },
}

/// Errors returned when reading frames from a video source.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SourceError {
    /// Source stream disconnected unexpectedly.
    #[error("video source disconnected")]
    Disconnected,

    /// Source emitted a pixel format that is not supported.
    #[error("unsupported source pixel format: {0}")]
    UnsupportedFormat(String),

    /// Source encountered a backend error.
    #[error("video source error: {0}")]
    Backend(#[source] ErrorCause),

    /// The pipeline has no source factory, so it cannot open, import or
    /// remove sources.
    #[error("video sources are not configured")]
    NotConfigured,

    /// No video source has this name.
    #[error("no video source is named '{0}'")]
    UnknownSource(SourceName),

    /// The default camera was requested, and there is no video source.
    #[error("no video source is available")]
    NoDefaultSource,

    /// The source factory opened a source without identifying metadata.
    #[error("the video source has no identifying metadata")]
    MissingMetadata,
}

/// Errors returned when publishing frames to a video sink.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SinkError {
    /// Sink stream disconnected unexpectedly.
    #[error("video sink disconnected")]
    Disconnected,

    /// Sink does not accept the frame pixel format.
    #[error("unsupported sink pixel format: {0}")]
    UnsupportedFormat(String),

    /// Sink encountered a backend error.
    #[error("video sink error: {0}")]
    Backend(#[source] ErrorCause),
}

/// Errors returned when configuring or applying frame effects.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum EffectError {
    /// Effect requires a depth map, but none was supplied.
    #[error("effect requires a depth map")]
    MissingDepthMap,

    /// Input frame dimensions do not match depth map dimensions.
    #[error(
        "depth map dimensions {depth_width}x{depth_height} do not match frame dimensions {frame_width}x{frame_height}"
    )]
    DimensionMismatch {
        /// Width of the input video frame.
        frame_width: u32,
        /// Height of the input video frame.
        frame_height: u32,
        /// Width of the depth map.
        depth_width: u32,
        /// Height of the depth map.
        depth_height: u32,
    },

    /// Effect identifier is not registered in the effect registry.
    #[error("unknown effect: {0}")]
    UnknownEffect(EffectId),

    /// The effect needs depth, and no depth model is loaded.
    #[error("effect '{0}' needs a depth model, and no model is loaded")]
    ModelRequired(EffectId),

    /// An effect parameter has a value that the effect does not accept.
    #[error("the {effect} effect does not accept {key} = '{value}': expected {expected}")]
    InvalidParameter {
        /// The effect.
        effect: EffectId,
        /// The parameter.
        key: String,
        /// The rejected value.
        value: String,
        /// A description of the values that the effect accepts.
        expected: String,
    },

    /// The settings name a parameter that the effect does not have.
    #[error("the {effect} effect has no parameter named '{key}'")]
    UnknownParameter {
        /// The effect.
        effect: EffectId,
        /// The unknown parameter.
        key: String,
    },

    /// Settings for one effect were given to another effect's factory.
    #[error("expected settings for the {expected} effect, got settings for {actual}")]
    WrongEffect {
        /// The effect that the factory builds.
        expected: EffectId,
        /// The effect that the settings are for.
        actual: EffectId,
    },

    /// The settings include a field that this effect does not take.
    #[error("the {effect} effect does not take {field}")]
    UnexpectedField {
        /// The effect.
        effect: EffectId,
        /// The field.
        field: String,
    },

    /// Frame construction failed while producing effect output.
    #[error(transparent)]
    Frame(#[from] FrameError),

    /// Depth validation failed while configuring or applying an effect.
    #[error(transparent)]
    Depth(#[from] DepthError),
}

/// A parameter value that its parser rejected. The effect that receives the
/// value adds the effect and the parameter's key, as
/// [`EffectError::InvalidParameter`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("'{value}' is not {expected}")]
pub struct InvalidValue {
    /// The rejected value.
    pub value: String,
    /// A description of the values that the parser accepts.
    pub expected: String,
}

impl InvalidValue {
    /// Describes the rejection of `value`, which is not `expected`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::InvalidValue;
    ///
    /// let err = InvalidValue::new("thick", "light, medium or heavy");
    /// assert_eq!(err.to_string(), "'thick' is not light, medium or heavy");
    /// ```
    #[must_use]
    pub fn new(value: &str, expected: &str) -> Self {
        Self {
            value: value.into(),
            expected: expected.into(),
        }
    }
}

/// Errors returned while running the video processing pipeline.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PipelineError {
    /// Reading from the video source failed.
    #[error(transparent)]
    Source(#[from] SourceError),

    /// Writing to the video sink failed.
    #[error(transparent)]
    Sink(#[from] SinkError),

    /// Depth estimation failed.
    #[error(transparent)]
    Depth(#[from] DepthError),

    /// Applying the active frame effect failed.
    #[error(transparent)]
    Effect(#[from] EffectError),
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[derive(Debug, Error)]
    #[error("outer")]
    struct Outer(#[source] std::io::Error);

    #[test]
    fn a_cause_equals_only_itself_and_keeps_the_error_chain() {
        let cause = ErrorCause::new(Outer(std::io::Error::other("inner")));
        let same = cause.clone();
        let similar = ErrorCause::new(Outer(std::io::Error::other("inner")));
        let err = ModelControlError::RemoveFailed {
            id: ModelId::new("s"),
            source: cause.clone(),
        };

        let chain: Vec<String> =
            std::iter::successors(Some(&err as &(dyn std::error::Error + 'static)), |e| {
                e.source()
            })
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            (cause == same, cause == similar, chain),
            (
                true,
                false,
                vec![
                    "could not remove model 's': outer".to_owned(),
                    "outer".to_owned(),
                    "inner".to_owned(),
                ]
            )
        );
    }
}
