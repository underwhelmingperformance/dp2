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
    /// The graph has no input that a patch embedding divides into a grid.
    #[error("the graph has no input that a patch embedding divides into a grid of patches")]
    NoPatchGrid,
    /// The head of a Depth Pro 2 graph halves the grid once, so a grid must
    /// have an even number of rows and of columns.
    #[error("a grid of {rows} by {columns} patches does not have even numbers of rows and columns")]
    UnevenPatchGrid {
        /// The rows that were asked for.
        rows: u32,
        /// The columns that were asked for.
        columns: u32,
    },
    /// A constant with one row for each patch is not a table of rotary
    /// position angles that the rewrite can compute for another grid.
    #[error("tensor {0} has one row for each patch and is not a rotary position table")]
    UnknownPositionTable(String),
    /// The graph has a patch grid and no table of rotary position angles.
    #[error("the graph has no rotary position tables")]
    NoPositionTables,
    /// The graph's shape constants give more than one count of the tokens
    /// that a frame has besides its patches.
    #[error("the graph's shape constants do not agree on the tokens besides the patches")]
    UnknownTokenCounts,
    /// The graph does not compute the depth from the focal length divided
    /// by the input's width, so the rewrite cannot keep the depth's scale.
    #[error("the graph does not divide a focal length input by the input's width")]
    UnknownDepthScale,
    /// A node that writes or reads `tensor` must stay single precision, and
    /// has no name to select it by.
    #[error("a node that uses tensor {tensor} must stay single precision and has no name")]
    UnnamedNode {
        /// The tensor at risk.
        tensor: String,
    },
}
