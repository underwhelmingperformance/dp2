// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Inspects and transforms the ONNX graphs of dp2's depth models, so a model
//! can be prepared for the runtime that will run it without Python tooling.

mod attention;
mod calibration;
mod error;
mod extract;
mod float16;
mod gemm;
mod grid;
mod model;
mod proto;

pub use calibration::{CALIBRATION_LIMIT, HALF_MAX, Overflow};
pub use error::GraphError;
pub use grid::PatchGrid;
pub use model::{Model, NodeSummary, TensorSummary};
