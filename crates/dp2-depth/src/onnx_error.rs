// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, path::PathBuf};

use dp2_core::{DepthError, ErrorCause, ExecutionProvider};

/// The ONNX model that a failure concerns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OnnxModel {
    /// The Depth Pro 2 model that estimates depth.
    Depth,
    /// The model that estimates the camera's focal length.
    FocalLength,
}

impl fmt::Display for OnnxModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Depth => "depth model",
            Self::FocalLength => "focal length model",
        })
    }
}

/// Why ONNX Runtime could not set up or run a model.
#[derive(Debug, thiserror::Error)]
pub(crate) enum OnnxError {
    /// The ONNX Runtime shared library could not be loaded.
    #[error("could not load the ONNX Runtime library '{}'", path.display())]
    RuntimeLibrary {
        /// The library.
        path: PathBuf,
        /// Why it could not be loaded.
        #[source]
        source: ort::LoadDynamicError,
    },

    /// Creating the ONNX Runtime environment failed.
    #[error("could not create the ONNX Runtime environment")]
    Environment(#[source] ort::Error),

    /// A session builder could not be created.
    #[error("could not create an ONNX Runtime session builder")]
    SessionBuilder(#[source] ort::Error),

    /// A session option could not be set.
    #[error("could not set the session's {option}")]
    SessionOption {
        /// The option.
        option: &'static str,
        /// Why it could not be set.
        #[source]
        source: ort::Error,
    },

    /// An execution provider could not be registered.
    #[error("could not enable the {provider} execution provider")]
    Provider {
        /// The provider.
        provider: ExecutionProvider,
        /// Why it could not be registered.
        #[source]
        source: ort::Error,
    },

    /// An execution provider plugin could not use its device.
    #[error("the {provider} execution provider plugin could not use its device")]
    PluginDevice {
        /// The provider.
        provider: ExecutionProvider,
    },

    /// The session cannot read a tensor in device memory, because dp2 does
    /// not know how its provider describes that memory.
    #[error("the {provider} execution provider cannot read a tensor in device memory")]
    NoDeviceMemory {
        /// The provider that runs the session.
        provider: ExecutionProvider,
    },

    /// A tensor in device memory has a different number of values from the
    /// model's input.
    #[error("the device tensor has {actual} values, not {expected}")]
    DeviceTensorLength {
        /// The number of values in the model's input.
        expected: usize,
        /// The number of values in the device tensor.
        actual: usize,
    },

    /// The model's depth output cannot be written into a tensor in device
    /// memory.
    #[error(
        "the model does not declare its '{output}' output as float32 values of the input's size"
    )]
    NoDeviceOutput {
        /// The output's name.
        output: String,
    },

    /// An input, output or state tensor could not be created.
    #[error("could not create the {tensor} tensor")]
    Tensor {
        /// The tensor's name.
        tensor: String,
        /// Why it could not be created.
        #[source]
        source: ort::Error,
    },

    /// Running a model failed.
    #[error("ONNX Runtime could not run the {0}")]
    Run(OnnxModel, #[source] ort::Error),

    /// A model did not return one of its outputs.
    #[error("the {model} did not return its '{output}' output")]
    MissingOutput {
        /// The model.
        model: OnnxModel,
        /// The output's name.
        output: String,
    },

    /// A model output has an element type other than float32 or float16.
    #[error("the {model}'s output is not float32 or float16")]
    UnexpectedOutputType {
        /// The model.
        model: OnnxModel,
    },
}

impl From<OnnxError> for DepthError {
    fn from(err: OnnxError) -> Self {
        Self::Inference(ErrorCause::new(err))
    }
}
