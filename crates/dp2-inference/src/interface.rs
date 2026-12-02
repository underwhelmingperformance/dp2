// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::ExecutionProvider;
use serde::{Deserialize, Serialize};
use zlink::introspect;

/// How the child loads a model. `Load` passes the model, and the focal
/// length model when `focal_model` is true, as file descriptors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub(crate) struct LoadSettings {
    /// The name by which later calls refer to the session.
    pub(crate) session: String,
    /// The execution provider preference, as `--execution-provider` takes it.
    pub(crate) execution_provider: String,
    /// Execution provider plugin libraries to register.
    pub(crate) provider_libraries: Vec<String>,
    /// The ONNX Runtime library to load, or `None` for the default.
    pub(crate) ort_dylib: Option<String>,
    /// Where execution providers keep the models that they compile.
    pub(crate) compiled_model_dir: Option<String>,
    /// The number of threads for ONNX Runtime's operators.
    pub(crate) intra_threads: Option<u32>,
    /// Whether `Load` also passes a focal length model.
    pub(crate) focal_model: bool,
    /// The PCI address of the daemon's GPU, in the form `dddd:bb:dd.f`, so the
    /// child runs the model on the same GPU.
    pub(crate) gpu_address: Option<String>,
    /// Providers that `auto` skips, because they failed with this model
    /// before.
    pub(crate) excluded_providers: Vec<ProviderInfo>,
    /// Whether the child gives the model a grid of patches of the frames'
    /// shape, when it can rewrite the model.
    pub(crate) fit_grid: bool,
    /// The size of the frames that the model will estimate, when the daemon
    /// knows it. Without it, a child that fits the grid keeps the exported
    /// grid and reports it.
    pub(crate) frames: Option<SizeInfo>,
}

/// How a graph handles the camera's focal length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
pub(crate) enum FocalInfo {
    /// The graph takes the focal length as an input.
    Input,
    /// The graph estimates the focal length and returns it.
    Output,
    /// The graph neither takes nor returns a focal length.
    Absent,
}

/// A size in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub(crate) struct SizeInfo {
    /// The width in pixels.
    pub(crate) width: u32,
    /// The height in pixels.
    pub(crate) height: u32,
}

/// A grid of patches: the model's input is `columns` patches wide and `rows`
/// patches high.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub(crate) struct GridInfo {
    /// The number of patches from top to bottom.
    pub(crate) rows: u32,
    /// The number of patches from left to right.
    pub(crate) columns: u32,
}

/// An ONNX Runtime execution provider, as the child reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ProviderInfo {
    /// The CPU provider.
    Cpu,
    /// NVIDIA CUDA.
    Cuda,
    /// AMD `MIGraphX`.
    Migraphx,
    /// Intel `OpenVINO`.
    Openvino,
    /// The cross-vendor WebGPU provider.
    Webgpu,
    /// Apple `CoreML`.
    Coreml,
}

impl From<ExecutionProvider> for ProviderInfo {
    fn from(provider: ExecutionProvider) -> Self {
        match provider {
            ExecutionProvider::Cpu => Self::Cpu,
            ExecutionProvider::Cuda => Self::Cuda,
            ExecutionProvider::Migraphx => Self::Migraphx,
            ExecutionProvider::OpenVino => Self::Openvino,
            ExecutionProvider::WebGpu => Self::Webgpu,
            ExecutionProvider::CoreMl => Self::Coreml,
        }
    }
}

impl From<ProviderInfo> for ExecutionProvider {
    fn from(provider: ProviderInfo) -> Self {
        match provider {
            ProviderInfo::Cpu => Self::Cpu,
            ProviderInfo::Cuda => Self::Cuda,
            ProviderInfo::Migraphx => Self::Migraphx,
            ProviderInfo::Openvino => Self::OpenVino,
            ProviderInfo::Webgpu => Self::WebGpu,
            ProviderInfo::Coreml => Self::CoreMl,
        }
    }
}

/// What the child loaded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct LoadReply {
    /// The model's input size.
    pub(crate) input: SizeInfo,
    /// How the graph handles the focal length.
    pub(crate) focal: FocalInfo,
    /// The focal length model's input size, when one is loaded.
    pub(crate) focal_model_input: Option<SizeInfo>,
    /// The execution provider that runs the model.
    pub(crate) execution_provider: ProviderInfo,
    /// The grid that the model was exported with, when `Load` asked the
    /// child to fit the grid and the model has one. The daemon works out
    /// from it whether frames of another shape need another grid.
    pub(crate) exported_grid: Option<GridInfo>,
}

/// The result of `Infer`. The depth is in the output slot, or in the output
/// buffer when `Infer` asked for one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct InferReply {
    /// The focal length in pixels at the model's input size, when the graph
    /// estimates it.
    pub(crate) focal_length_px: Option<f32>,
    /// Nanoseconds from reading the input tensor to producing the depth.
    pub(crate) elapsed_ns: u64,
}

/// The result of `EstimateFocalLength`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct FocalReply {
    /// The focal length in pixels at the focal length model's input size, or
    /// `None` when no focal length model is loaded.
    pub(crate) focal_length_px: Option<f32>,
}

/// The largest magnitude of one tensor while `Calibrate` ran the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::CustomType)]
pub(crate) struct TensorMagnitude {
    /// The tensor's name in the graph.
    pub(crate) tensor: String,
    /// The largest magnitude, or `None` when a value was not a number.
    pub(crate) magnitude: Option<f64>,
}

/// The result of `Calibrate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct CalibrateReply {
    /// Each float tensor of the model and its largest magnitude.
    pub(crate) magnitudes: Vec<TensorMagnitude>,
    /// The nodes that a half-precision variant must keep in single
    /// precision, as `dp2-graph` selects them from the magnitudes.
    pub(crate) single_precision: Vec<String>,
    /// The nodes to keep in single precision when the tensors that exceeded
    /// half precision's range are left to the backend. The list equals
    /// `single_precision` when no tensor exceeded the range.
    pub(crate) single_precision_in_range: Vec<String>,
}

/// The largest relative peak error of a node on the target provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::CustomType)]
pub(crate) struct NodeError {
    /// The node's name in the original graph.
    pub(crate) node: String,
    /// The measured error, or `None` for a non-finite error.
    pub(crate) relative_peak: Option<f64>,
}

/// The result of `Measure`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct MeasureReply {
    /// The measured error of every probed node.
    pub(crate) errors: Vec<NodeError>,
}

/// The result of `BindTensor` and `BindOutput`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct TensorBinding {
    /// Whether the child imported the DMA-BUF into its device, so `Infer`
    /// can read the input tensor from it or write the depth into it.
    pub(crate) imported: bool,
}

/// The reply to a call that returns nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub(crate) struct Acknowledged {
    /// Always `true`.
    pub(crate) ok: bool,
}

/// The errors that the child returns.
#[derive(Debug, Clone, PartialEq, Eq, zlink::ReplyError, introspect::ReplyError)]
#[zlink(interface = "uk.org.orangesquash.dp2.Inference")]
pub enum InferenceServiceError {
    /// No session has this name.
    UnknownSession {
        /// The name that the call gave.
        session: String,
    },
    /// The call passed the wrong number of file descriptors.
    WrongDescriptors {
        /// The number that the call needs.
        expected: u32,
        /// The number that the call passed.
        received: u32,
    },
    /// `Infer` or `EstimateFocalLength` came before `Bind`.
    NotBound {
        /// The session.
        session: String,
    },
    /// `Infer` asked for the imported tensor, but the session has imported
    /// none.
    NoImportedTensor {
        /// The session.
        session: String,
    },
    /// `Infer` asked for an output buffer that the session has not imported.
    NoOutputBuffer {
        /// The session.
        session: String,
        /// The buffer's number.
        buffer: u32,
    },
    /// The execution provider preference is not one that dp2 knows.
    UnknownExecutionProvider {
        /// The preference that `Load` gave.
        execution_provider: String,
    },
    /// The model could not be loaded.
    LoadFailed {
        /// ONNX Runtime's or dp2's description of the failure.
        description: String,
    },
    /// The model could not run.
    InferFailed {
        /// ONNX Runtime's or dp2's description of the failure.
        description: String,
    },
    /// The model could not be converted.
    ConversionFailed {
        /// dp2-graph's or the operating system's description of the failure.
        description: String,
    },
    /// The model could not be calibrated.
    CalibrationFailed {
        /// ONNX Runtime's, dp2-graph's or dp2's description of the failure.
        description: String,
    },
    /// The target provider could not measure the operators.
    MeasurementFailed {
        /// The cause of the failed measurement.
        description: String,
    },
    /// A slot could not be read or written.
    SlotFailed {
        /// The operating system's description of the failure.
        description: String,
    },
}

impl std::fmt::Display for InferenceServiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSession { session } => {
                write!(f, "no inference session is named {session:?}")
            }
            Self::WrongDescriptors { expected, received } => {
                write!(
                    f,
                    "the call needs {expected} file descriptors and passed {received}"
                )
            }
            Self::NotBound { session } => write!(f, "the session {session:?} has no slots yet"),
            Self::NoImportedTensor { session } => {
                write!(f, "the session {session:?} has imported no input tensor")
            }
            Self::NoOutputBuffer { session, buffer } => {
                write!(
                    f,
                    "the session {session:?} has not imported output buffer {buffer}"
                )
            }
            Self::UnknownExecutionProvider { execution_provider } => {
                write!(
                    f,
                    "{execution_provider:?} is not an execution provider that dp2 knows"
                )
            }
            Self::LoadFailed { description } => {
                write!(f, "could not load the model: {description}")
            }
            Self::InferFailed { description } => {
                write!(f, "the model could not run: {description}")
            }
            Self::ConversionFailed { description } => {
                write!(f, "could not convert the model: {description}")
            }
            Self::CalibrationFailed { description } => {
                write!(f, "could not calibrate the model: {description}")
            }
            Self::MeasurementFailed { description } => {
                write!(f, "could not measure operator precision: {description}")
            }
            Self::SlotFailed { description } => write!(f, "could not use a slot: {description}"),
        }
    }
}

impl std::error::Error for InferenceServiceError {}
