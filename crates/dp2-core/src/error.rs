// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use thiserror::Error;

use crate::{EffectId, JobId, ModelId, SourceName};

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
    Inference(String),

    /// No depth model has been loaded yet.
    #[error("no Depth Pro 2 model is loaded")]
    NoModelLoaded,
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
    SettingsNotSaved(String),

    /// Removing the model's files failed.
    #[error("could not remove model '{id}': {message}")]
    RemoveFailed {
        /// The model.
        id: ModelId,
        /// Why the files could not be removed.
        message: String,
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
    Backend(String),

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
    Backend(String),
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
