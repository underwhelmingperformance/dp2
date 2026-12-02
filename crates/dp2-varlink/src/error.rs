// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::{EffectError, InvalidSourceName, ModelControlError, SourceError};
use thiserror::Error;
use zlink::introspect;

/// Typed Varlink method errors returned over the `uk.org.orangesquash.dp2`
/// interface.
#[derive(Debug, Clone, PartialEq, Eq, zlink::ReplyError, introspect::ReplyError)]
#[zlink(interface = "uk.org.orangesquash.dp2")]
pub enum Dp2ServiceError {
    /// The queue for this request is full.
    ControlBusy,

    /// The worker could not complete the request.
    ControlWorkerStopped,

    /// Requested effect identifier is not registered with the running pipeline.
    UnknownEffect {
        /// Unrecognised effect identifier.
        id: String,
    },

    /// The requested effect needs depth, and no depth model is loaded.
    ModelRequired {
        /// The effect that needs a model.
        effect: String,
    },

    /// One or more effect parameters failed validation.
    InvalidParameter {
        /// Explanation of the validation failure.
        message: String,
    },

    /// The request supplied an empty source name.
    InvalidSourceName,

    /// No video source has the requested name.
    SourceNotFound {
        /// The requested name.
        name: String,
    },

    /// Discovering, switching, importing, or removing a video source failed.
    SourceFailed {
        /// Explanation of the source failure.
        message: String,
    },

    /// The requested model is not in the catalogue.
    ModelNotFound {
        /// Unrecognised model identifier.
        id: String,
    },

    /// No unfinished model job has the requested identifier.
    NoSuchJob {
        /// Unrecognised job identifier.
        id: u64,
    },

    /// The model is not downloaded, and the daemon cannot download models.
    DownloadDisabled {
        /// The model.
        id: String,
    },

    /// The model is a file that the daemon was configured with, which it
    /// does not download.
    NotDownloadable {
        /// The model.
        id: String,
    },

    /// The daemon cannot download models, so it cannot refresh them.
    RefreshDisabled,

    /// Downloads cannot be turned on, because the daemon was started with
    /// `--no-auto-download` or has no model cache.
    DownloadsLocked,

    /// The changed setting could not be saved, so it was not changed.
    SettingsNotSaved {
        /// Why the setting could not be saved.
        message: String,
    },

    /// The model is not a downloaded copy in the model cache.
    NotRemovable {
        /// The model.
        id: String,
    },

    /// The model is active or has an unfinished job.
    ModelInUse {
        /// The model.
        id: String,
    },

    /// Removing the model's files failed.
    RemoveFailed {
        /// The model.
        id: String,
        /// Why the files could not be removed.
        message: String,
    },

    /// A model request could not be queued.
    ModelFailed {
        /// Explanation of the model failure.
        message: String,
    },

    /// Generating a preview frame failed.
    PreviewFailed {
        /// Explanation of the preview failure.
        message: String,
    },
}

impl std::fmt::Display for Dp2ServiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ControlBusy => f.write_str("the control queue is full"),
            Self::ControlWorkerStopped => f.write_str("the control worker stopped"),
            Self::UnknownEffect { id } => write!(f, "unknown effect: {id}"),
            Self::ModelRequired { effect } => {
                write!(
                    f,
                    "effect {effect} needs a depth model, and no model is loaded"
                )
            }
            Self::InvalidParameter { message } => write!(f, "invalid parameter: {message}"),
            Self::InvalidSourceName => write!(f, "{InvalidSourceName}"),
            Self::SourceNotFound { name } => write!(f, "no video source is named {name}"),
            Self::SourceFailed { message } => write!(f, "source error: {message}"),
            Self::ModelNotFound { id } => write!(f, "unknown model: {id}"),
            Self::NoSuchJob { id } => write!(f, "no unfinished model job with id {id}"),
            Self::DownloadDisabled { id } => {
                write!(f, "model {id} is not downloaded and downloads are disabled")
            }
            Self::NotDownloadable { id } => {
                write!(
                    f,
                    "model {id} is a configured file, which dp2 does not download"
                )
            }
            Self::RefreshDisabled => {
                write!(
                    f,
                    "model downloads are disabled, so models cannot be refreshed"
                )
            }
            Self::DownloadsLocked => write!(
                f,
                "model downloads are turned off for this daemon and cannot be turned on"
            ),
            Self::SettingsNotSaved { message } => {
                write!(f, "could not save the setting: {message}")
            }
            Self::NotRemovable { id } => write!(f, "model {id} is not in the model cache"),
            Self::ModelInUse { id } => write!(f, "model {id} is active or has an unfinished job"),
            Self::RemoveFailed { id, message } => {
                write!(f, "could not remove model {id}: {message}")
            }
            Self::ModelFailed { message } => write!(f, "model error: {message}"),
            Self::PreviewFailed { message } => write!(f, "preview error: {message}"),
        }
    }
}

impl std::error::Error for Dp2ServiceError {}

impl From<InvalidSourceName> for Dp2ServiceError {
    fn from(_: InvalidSourceName) -> Self {
        Self::InvalidSourceName
    }
}

impl From<SourceError> for Dp2ServiceError {
    fn from(err: SourceError) -> Self {
        match err {
            SourceError::UnknownSource(name) => Self::SourceNotFound { name: name.into() },
            other => Self::SourceFailed {
                message: other.to_string(),
            },
        }
    }
}

impl From<EffectError> for Dp2ServiceError {
    fn from(err: EffectError) -> Self {
        match err {
            EffectError::UnknownEffect(id) => Self::UnknownEffect { id: id.into() },
            EffectError::ModelRequired(id) => Self::ModelRequired { effect: id.into() },
            other => Self::InvalidParameter {
                message: other.to_string(),
            },
        }
    }
}

impl From<ModelControlError> for Dp2ServiceError {
    fn from(err: ModelControlError) -> Self {
        match err {
            ModelControlError::UnknownModel(id) => Self::ModelNotFound { id: id.into() },
            ModelControlError::NoSuchJob(id) => Self::NoSuchJob { id: id.into() },
            ModelControlError::DownloadDisabled(id) => Self::DownloadDisabled { id: id.into() },
            ModelControlError::NotDownloadable(id) => Self::NotDownloadable { id: id.into() },
            ModelControlError::RefreshDisabled => Self::RefreshDisabled,
            ModelControlError::DownloadsLocked => Self::DownloadsLocked,
            ModelControlError::SettingsNotSaved(cause) => Self::SettingsNotSaved {
                message: cause.to_string(),
            },
            ModelControlError::NotRemovable(id) => Self::NotRemovable { id: id.into() },
            ModelControlError::ModelInUse(id) => Self::ModelInUse { id: id.into() },
            ModelControlError::RemoveFailed { id, source } => Self::RemoveFailed {
                id: id.into(),
                message: source.to_string(),
            },
            other => Self::ModelFailed {
                message: other.to_string(),
            },
        }
    }
}

/// Transport, protocol, and service errors returned by
/// [`crate::Dp2VarlinkClient`] and [`crate::serve_on_listener`].
#[derive(Debug, Error)]
pub enum VarlinkError {
    /// Underlying Varlink transport or framing error.
    #[error("varlink transport error: {0}")]
    Transport(#[from] zlink::Error),

    /// Filesystem or socket setup error.
    #[error("socket I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Error returned by the remote `uk.org.orangesquash.dp2` service.
    #[error(transparent)]
    Service(#[from] Dp2ServiceError),

    /// Effect configuration could not be converted to or from wire types.
    #[error(transparent)]
    Effect(#[from] dp2_core::EffectError),

    /// The service answered a method that declares no errors with an error
    /// reply.
    #[error("the service returned an error for a method that declares no errors")]
    EmptyErrorReply,
}

#[cfg(test)]
mod tests {
    use dp2_core::{ModelId, SourceName};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::unknown(
        SourceError::UnknownSource(SourceName::new("cam9").expect("a test source has a name")),
        Dp2ServiceError::SourceNotFound { name: "cam9".into() }
    )]
    #[case::no_default(
        SourceError::NoDefaultSource,
        Dp2ServiceError::SourceFailed { message: "no video source is available".into() }
    )]
    fn source_errors_map_to_service_errors(
        #[case] err: SourceError,
        #[case] expected: Dp2ServiceError,
    ) {
        assert_eq!(Dp2ServiceError::from(err), expected);
    }

    #[rstest]
    #[case::unknown(
        ModelControlError::UnknownModel(ModelId::new("x")),
        Dp2ServiceError::ModelNotFound { id: "x".into() }
    )]
    #[case::stopped(
        ModelControlError::Stopped,
        Dp2ServiceError::ModelFailed { message: "the model manager has stopped".into() }
    )]
    fn model_errors_map_to_service_errors(
        #[case] err: ModelControlError,
        #[case] expected: Dp2ServiceError,
    ) {
        assert_eq!(Dp2ServiceError::from(err), expected);
    }
}
