// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Runs dp2's depth model in a child process, as `docs/inference-process.md`
//! describes. The child serves the `uk.org.orangesquash.dp2.Inference`
//! Varlink interface on a socket that the daemon passes to it, and, on
//! Linux, `RemoteSession` runs a model in the child through that interface.

mod backoff;
mod deadline;
mod interface;
#[cfg(target_os = "linux")]
mod linux;
mod memory_max;
mod outcomes;

pub use backoff::Backoff;
pub use deadline::Deadline;
pub use interface::{
    Acknowledged, CalibrateReply, FocalInfo, FocalReply, INTERFACE_NAME, InferReply,
    InferenceServiceError, LoadReply, LoadSettings, ProviderInfo, SizeInfo, TensorBinding,
    TensorMagnitude,
};
#[cfg(target_os = "linux")]
pub use linux::{
    Calibration, ChildEstimatorLoader, ChildVariantMaker, InferenceError, RemoteSession,
    SupervisedSession, VariantWorker, serve_child,
};
pub use memory_max::{ChildMemoryMax, InvalidChildMemoryMax};
pub use outcomes::{FileVersion, OutcomeKey, OutcomeRecorder, ProviderFailure, ProviderOutcomes};
