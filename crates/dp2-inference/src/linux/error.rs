// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::InferenceServiceError;

/// Why the child process or the connection to it failed.
#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    /// The child process could not be started, or a slot could not be
    /// created.
    #[error("an I/O operation failed")]
    Io(#[from] std::io::Error),
    /// A system call failed.
    #[error("a system call failed")]
    System(#[from] rustix::io::Errno),
    /// The Varlink connection failed.
    #[error("the connection to the inference process failed")]
    Varlink(#[from] zlink::Error),
    /// The kernel killed the child because it ran out of memory.
    #[error("the inference process was killed by the kernel's out-of-memory killer")]
    OutOfMemory,
    /// The child returned an error.
    #[error(transparent)]
    Service(#[from] InferenceServiceError),
    /// The inference process did not answer a call within the session's
    /// [`Deadline`](crate::Deadline), so the session killed it.
    #[error("the inference process did not answer within {limit:?}")]
    DeadlineExceeded {
        /// The limit for the call.
        limit: std::time::Duration,
    },
    /// The inference process failed, and the next one has not started yet.
    #[error("the inference process is restarting")]
    Restarting,
    /// Shutdown cancelled the child call.
    #[error("shutdown cancelled the inference call")]
    Cancelled,
    /// The runtime that drives the connection has shut down.
    #[error("the connection to the inference process has shut down")]
    Stopped,
    /// The daemon did not pass the child a connected Unix socket.
    #[error("the inference process was not given a connected Unix socket")]
    NoSocket,
    /// The child replied with a size that is not a valid frame size.
    #[error("the inference process reported an invalid size")]
    InvalidSize(#[from] dp2_core::FrameError),
    /// Variant calibration and validation require at least one input frame.
    #[error("no input frames are available to check the variant")]
    NoCalibrationFrames,
}

impl InferenceError {
    /// Whether the child process itself failed: the connection closed, the
    /// child missed a deadline, or the session's runtime stopped. A child that
    /// returns an error has not failed in this sense.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_inference::InferenceError;
    ///
    /// let hung = InferenceError::DeadlineExceeded {
    ///     limit: Duration::from_secs(2),
    /// };
    /// assert!(hung.is_child_failure());
    /// assert!(!InferenceError::NoSocket.is_child_failure());
    /// ```
    #[must_use]
    pub const fn is_child_failure(&self) -> bool {
        matches!(
            self,
            Self::Varlink(_) | Self::DeadlineExceeded { .. } | Self::Stopped | Self::OutOfMemory
        )
    }
}
