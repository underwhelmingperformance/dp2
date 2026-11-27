// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::PathBuf;

/// An ONNX model could not be read, written or transformed.
#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    /// The model file could not be read or written.
    #[error("could not access {path}")]
    Io {
        /// The model file.
        path: PathBuf,
        /// The cause.
        #[source]
        source: std::io::Error,
    },
    /// The file is not a valid ONNX model.
    #[error("{path} is not a valid ONNX model")]
    Decode {
        /// The model file.
        path: PathBuf,
        /// The cause.
        #[source]
        source: prost::DecodeError,
    },
    /// The model has no graph.
    #[error("the model has no graph")]
    MissingGraph,
    /// The graph uses an operator that the transformation does not handle.
    #[error("the graph uses the {0} operator, which the conversion does not handle")]
    UnsupportedOperator(String),
    /// A name is not a tensor of the graph, or the graph does not record its
    /// type.
    #[error("the graph has no typed tensor called {0}")]
    UnknownTensor(String),
    /// A subgraph needs tensors that its inputs do not provide.
    #[error("the outputs also need {}", .0.join(", "))]
    MissingInputs(Vec<String>),
    /// A tensor's data is stored outside the model file.
    #[error("tensor {0} is stored outside the model file")]
    ExternalData(String),
    /// A node that writes or reads `tensor` must stay single precision, and
    /// has no name to select it by.
    #[error("a node that uses tensor {tensor} must stay single precision and has no name")]
    UnnamedNode {
        /// The tensor at risk.
        tensor: String,
    },
}
