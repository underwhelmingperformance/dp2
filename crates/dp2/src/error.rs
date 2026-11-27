// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::{JobId, ModelId};
use thiserror::Error;

/// Top-level error type for the `dp2` CLI and daemon.
#[derive(Debug, Error)]
pub enum AppError {
    /// Invalid frame configuration.
    #[error(transparent)]
    Frame(#[from] dp2_core::FrameError),

    /// Invalid depth configuration or inference error.
    #[error(transparent)]
    Depth(#[from] dp2_core::DepthError),

    /// Invalid effect configuration.
    #[error(transparent)]
    Effect(#[from] dp2_core::EffectError),

    /// Runtime video pipeline failure.
    #[error(transparent)]
    Pipeline(#[from] dp2_core::PipelineError),

    /// PipeWire setup or streaming failure.
    #[error(transparent)]
    PipeWire(#[from] dp2_pipewire::PipeWireError),

    /// Varlink server or client failure.
    #[error(transparent)]
    Varlink(#[from] dp2_varlink::VarlinkError),

    /// JSON formatting failure.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Standard I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// Model cache download or verification failure.
    #[error(transparent)]
    ModelStore(#[from] dp2_depth::ModelStoreError),

    /// The HTTP client for Hugging Face could not be built.
    #[error(transparent)]
    Remote(#[from] dp2_depth::RemoteError),

    /// A followed model job finished without success.
    #[error("model job {id} did not complete: {reason}")]
    JobFailed {
        /// Identifier of the job.
        id: JobId,
        /// Failure or cancellation message reported by the daemon.
        reason: String,
    },

    /// A refresh job finished, but some models could not be refreshed.
    #[error(
        "could not refresh every model: {}",
        failures.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
    )]
    RefreshIncomplete {
        /// Each model that kept its cached copy or failed.
        failures: Vec<RefreshFailure>,
    },

    /// Varlink socket path was not provided and `XDG_RUNTIME_DIR` is unset.
    #[error("no Varlink socket path configured; pass --socket or set XDG_RUNTIME_DIR")]
    MissingSocketPath,

    /// Pipeline worker thread panicked.
    #[error("pipeline worker thread terminated unexpectedly")]
    PipelinePanicked,

    /// The inference process failed.
    #[cfg(target_os = "linux")]
    #[error(transparent)]
    Inference(#[from] dp2_inference::InferenceError),

    /// The thread that serves the inference process panicked.
    #[error("the inference thread terminated unexpectedly")]
    InferenceThread(#[from] tokio::task::JoinError),

    /// The inference process runs only on Linux.
    #[cfg(not(target_os = "linux"))]
    #[error("the inference process runs only on Linux")]
    InferenceUnsupported,
}

/// A model that a refresh job could not refresh, with the daemon's reason.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{id} ({})", reason.as_deref().unwrap_or("no reason given"))]
pub struct RefreshFailure {
    /// The model.
    pub id: ModelId,
    /// The reason that the daemon reported, if any.
    pub reason: Option<String>,
}
