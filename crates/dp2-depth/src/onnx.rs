// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    ffi::CStr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use dp2_core::{
    DepthError, DepthEstimator, DepthMap, Dimensions, ErrorCause, ExecutionProvider, PciAddress,
    VideoFrame,
};
use dp2_gpu::LazyGpuContext;
use half::f16;
use ndarray::{Array1, ArrayView4};
use ort::{
    AsPointer,
    device::Device,
    environment::Environment,
    memory::{Allocator, DeviceType, MemoryInfo},
    session::{
        OutputSelector, RunOptions, Session, SessionInputValue, SessionOutputs,
        builder::GraphOptimizationLevel,
    },
    value::{DynValue, Shape, Tensor, TensorElementType, TensorRef, ValueType},
};
use tracing::{debug, info, info_span, warn};

use crate::{
    DEFAULT_FOV_DEGREES, DepthPro2Config, DeviceTensor, FocalLengthPolicy, SharedTensor,
    StateMemory,
    config::default_ort_dylib_name,
    depth_output::{DepthOutput, DepthValues},
    device_tensor::DeviceMemory,
    focal_length_from_fov, frame_to_nchw_f32,
    onnx_error::{OnnxError, OnnxModel},
    pixel_input::Preprocessing,
    preprocess::scale_focal_length,
    provider_library::{
        choose_device, compiled_model_cache, plugin_options, plugin_provider, provider_libraries,
    },
    stream_state::StreamState,
};

/// Element type of a streaming temporal state tensor carried between frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateDtype {
    /// 32-bit IEEE floating point.
    F32,
    /// 16-bit IEEE floating point.
    F16,
    /// 64-bit signed integer.
    I64,
    /// Boolean flag tensor.
    Bool,
}

/// Description of one streaming state tensor pair (`past_*` input ->
/// `present_*` output).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateTensorSpec {
    /// Name of the input tensor carrying previous-frame state.
    pub past_name: String,
    /// Name of the output tensor returning updated state.
    pub present_name: String,
    /// Concrete shape of the tensor.
    pub shape: Vec<usize>,
    /// Element type of the tensor.
    pub dtype: StateDtype,
}

/// Parsed input/output contract of a Depth Pro 2 ONNX graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSpec {
    /// Input spatial dimensions expected by `pixel_values`.
    pub input_dimensions: Dimensions,
    /// How the graph takes or gives the focal length.
    pub focal: GraphFocal,
    /// Streaming temporal state tensors carried between calls.
    pub state_specs: Vec<StateTensorSpec>,
    /// Output tensor name containing metric depth in metres.
    pub depth_output_name: String,
}

/// How a graph takes or gives the camera's focal length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphFocal {
    /// The graph takes the focal length in pixels as its `f_px` input.
    Input,
    /// The graph estimates the focal length and returns it in this output.
    Output(String),
    /// The graph neither takes nor gives the focal length.
    Absent,
}

/// Why an ONNX graph's inputs and outputs do not describe a Depth Pro 2
/// model that dp2 can run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum GraphSpecError {
    /// The graph has no `pixel_values` input.
    #[error("the ONNX graph has no 'pixel_values' input")]
    MissingPixelValues,

    /// The `pixel_values` input is not a 4D tensor `[T, 3, H, W]`.
    #[error("expected a 4D pixel_values input [T, 3, H, W], got shape {0:?}")]
    PixelValuesRank(Vec<i64>),

    /// The `pixel_values` input has a width or height that is not a positive
    /// fixed size.
    #[error("pixel_values must have a positive fixed size, got {width}x{height}")]
    InvalidInputSize {
        /// The width dimension.
        width: i64,
        /// The height dimension.
        height: i64,
    },

    /// A streaming state input has no output that returns its next state.
    #[error("streaming input '{input}' has no matching output '{output}'")]
    MissingPresentOutput {
        /// The state input.
        input: String,
        /// The output that the graph should declare.
        output: String,
    },

    /// A streaming state input has a dynamic or negative dimension.
    #[error("streaming state input '{input}' has dynamic or negative dimension {dimension}")]
    DynamicStateDimension {
        /// The state input.
        input: String,
        /// The dimension.
        dimension: i64,
    },

    /// A streaming state input has an element type that dp2 does not support.
    #[error("streaming state input '{0}' has an unsupported element type")]
    UnsupportedStateType(String),

    /// The graph declares no outputs.
    #[error("the ONNX graph declares no outputs")]
    NoOutputs,
}

impl From<GraphSpecError> for DepthError {
    fn from(err: GraphSpecError) -> Self {
        Self::Inference(ErrorCause::new(err))
    }
}

impl GraphSpec {
    /// Inspects raw input and output descriptions to derive a [`GraphSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphSpecError`] if `pixel_values` is missing or has an
    /// invalid shape, if a streaming state tensor has no matching output or a
    /// dynamic or unsupported shape or type, or if the graph has no outputs.
    fn from_signatures(
        inputs: &[(String, Vec<i64>, Option<StateDtype>)],
        outputs: &[String],
    ) -> Result<Self, GraphSpecError> {
        let (_, pixel_shape, _) = inputs
            .iter()
            .find(|(name, _, _)| name == "pixel_values")
            .ok_or(GraphSpecError::MissingPixelValues)?;

        let [_, _, height, width] = pixel_shape[..] else {
            return Err(GraphSpecError::PixelValuesRank(pixel_shape.clone()));
        };
        let dimension = |value: i64| u32::try_from(value).ok().filter(|value| *value > 0);
        let (Some(width), Some(height)) = (dimension(width), dimension(height)) else {
            return Err(GraphSpecError::InvalidInputSize { width, height });
        };
        let input_dimensions =
            Dimensions::new(width, height).map_err(|_| GraphSpecError::InvalidInputSize {
                width: width.into(),
                height: height.into(),
            })?;

        let mut state_specs = Vec::new();
        for (name, shape, dtype) in inputs {
            let Some(present_name) = state_output_name(name) else {
                continue;
            };
            if !outputs.iter().any(|o| o == &present_name) {
                return Err(GraphSpecError::MissingPresentOutput {
                    input: name.clone(),
                    output: present_name,
                });
            }
            let concrete_shape = shape
                .iter()
                .map(|&d| {
                    usize::try_from(d).map_err(|_| GraphSpecError::DynamicStateDimension {
                        input: name.clone(),
                        dimension: d,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let dtype = dtype.ok_or_else(|| GraphSpecError::UnsupportedStateType(name.clone()))?;
            state_specs.push(StateTensorSpec {
                past_name: name.clone(),
                present_name,
                shape: concrete_shape,
                dtype,
            });
        }

        let depth_output_name = outputs
            .iter()
            .find(|name| name.as_str() == "depth_meters" || name.as_str() == "depth")
            .or_else(|| outputs.first())
            .cloned()
            .ok_or(GraphSpecError::NoOutputs)?;

        let focal_output = outputs
            .iter()
            .find(|name| name.as_str() == "f_px" || name.as_str() == "focallength_px")
            .cloned();
        let focal = if inputs.iter().any(|(name, _, _)| name == "f_px") {
            GraphFocal::Input
        } else {
            focal_output.map_or(GraphFocal::Absent, GraphFocal::Output)
        };

        Ok(Self {
            input_dimensions,
            focal,
            state_specs,
            depth_output_name,
        })
    }

    /// Returns `true` if this graph maintains temporal state tensors across
    /// frames.
    #[must_use]
    fn is_streaming(&self) -> bool {
        !self.state_specs.is_empty()
    }
}

/// The name of the output that returns the next value of the streaming state
/// input `input`: a `past_*` input pairs with the `present_*` output of the
/// same suffix. Returns `None` when `input` is not a state input.
///
/// # Examples
///
/// ```
/// use dp2_depth::state_output_name;
///
/// assert_eq!(
///     state_output_name("past_keys_5"),
///     Some("present_keys_5".to_owned())
/// );
/// assert_eq!(state_output_name("pixel_values"), None);
/// ```
#[must_use]
pub fn state_output_name(input: &str) -> Option<String> {
    input
        .strip_prefix("past_")
        .map(|suffix| format!("present_{suffix}"))
}

struct FocalSession {
    session: Session,
    input_dimensions: Dimensions,
    output_name: String,
}

/// A Depth Pro 2 model loaded into ONNX Runtime. It turns an input tensor
/// into raw depth at the model's input size, and keeps a streaming graph's
/// temporal state between calls. Everything that depends on the frame, such
/// as preprocessing and resizing the depth map, happens outside it.
pub struct DepthSession {
    // Fields drop in this order. A plugin frees a state tensor in its
    // device's memory through an allocator that belongs to the session, so
    // the state goes before the session, and both go before the environment.
    state: StreamState,
    /// The allocator that ort wants with a depth output in device memory,
    /// once a run has written one. It belongs to the session too.
    output_allocator: Option<Allocator>,
    session: Session,
    focal_model: Option<FocalSession>,
    spec: GraphSpec,
    execution_provider: ExecutionProvider,
    device_memory: DeviceMemory,
    _env: Environment,
}

/// A loaded Depth Pro 2 model that turns input tensors into raw depth at
/// the model's input size. [`DepthSession`] runs the model in this process.
pub trait TensorSession: Send {
    /// The model's inputs and outputs.
    fn graph_spec(&self) -> &GraphSpec;

    /// The execution provider that runs the model.
    fn execution_provider(&self) -> ExecutionProvider;

    /// The input size of the focal length model, or `None` when none is
    /// loaded.
    fn focal_model_input(&self) -> Option<Dimensions>;

    /// Runs the model on `pixels`, a 1x3xHxW tensor at the model's input
    /// size, with `focal_length_px` at that size for a graph that takes the
    /// focal length as an input.
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] when the model cannot run.
    fn infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError>;

    /// Whether the session can read its input from a [`SharedTensor`]. When
    /// it can, the estimator preprocesses into a DMA-BUF.
    fn reads_shared_tensors(&self) -> bool {
        false
    }

    /// Runs the model as [`TensorSession::infer`] does. `shared`, when the
    /// estimator has one, is a DMA-BUF that contains the same values as
    /// `pixels`, and a session that reads shared tensors may read it instead.
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] when the model cannot run.
    fn infer_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        let _ = shared;
        self.infer(pixels, focal_length_px)
    }

    /// Prepares the session for frames of `frames`. A session that can give
    /// its model another grid of patches loads the model again for a grid of
    /// the frames' shape, and [`TensorSession::graph_spec`] then reports the
    /// new input size. Any other session does nothing.
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] when the model cannot be loaded again.
    fn fit(&mut self, frames: Dimensions) -> Result<(), DepthError> {
        let _ = frames;
        Ok(())
    }

    /// Whether the session can write the depth into a [`SharedTensor`].
    /// When it can, the estimator offers it a buffer on the GPU for each
    /// frame.
    fn writes_shared_tensors(&self) -> bool {
        false
    }

    /// Runs the model as [`TensorSession::infer_shared`] does. `output` is
    /// a DMA-BUF with room for one `f32` for each pixel of the model's
    /// input, and a session that writes shared tensors may write the depth
    /// into it and return [`SharedDepth::Written`].
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] when the model cannot run.
    fn infer_to_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        output: SharedTensor<'_>,
        focal_length_px: Option<f32>,
    ) -> Result<SharedDepth, DepthError> {
        let _ = output;
        self.infer_shared(pixels, shared, focal_length_px)
            .map(SharedDepth::Host)
    }

    /// Runs the focal length model on `pixels`, a tensor at
    /// [`TensorSession::focal_model_input`], and returns the focal length at
    /// that size, or `None` when no focal length model is loaded.
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] when the model cannot run.
    fn estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, DepthError>;

    /// Forgets the temporal state of a streaming graph.
    fn reset(&mut self);

    /// Frees what the session can load again, such as the process that runs
    /// the model. The next inference loads it again. A session in this
    /// process keeps its model.
    fn release(&mut self) {}
}

impl TensorSession for DepthSession {
    fn graph_spec(&self) -> &GraphSpec {
        Self::graph_spec(self)
    }

    fn execution_provider(&self) -> ExecutionProvider {
        Self::execution_provider(self)
    }

    fn focal_model_input(&self) -> Option<Dimensions> {
        Self::focal_model_input(self)
    }

    fn infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        Self::infer(self, pixels, focal_length_px)
    }

    fn estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, DepthError> {
        Self::estimate_focal_length(self, pixels)
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

/// The depth that a [`DepthSession`] produced, at the model's input size.
#[derive(Debug, Clone, PartialEq)]
pub struct RawDepth {
    /// Metric depth for each pixel of the model's input, row by row. The
    /// values are shared, so a depth map takes them without a copy.
    pub values_meters: Arc<[f32]>,
    /// The focal length in pixels at the model's input size, when the graph
    /// estimates it.
    pub focal_length_px: Option<f32>,
}

/// Where a [`TensorSession`] left the depth of a run that was offered a
/// shared tensor for it.
#[derive(Debug, Clone, PartialEq)]
pub enum SharedDepth {
    /// The session wrote the depth into the shared tensor.
    Written {
        /// The focal length in pixels at the model's input size, when the
        /// graph estimates it.
        focal_length_px: Option<f32>,
    },
    /// The session returned the depth in host memory, and the shared tensor
    /// contains nothing of use.
    Host(RawDepth),
}

impl DepthSession {
    /// Loads ONNX Runtime and the model that `config` names, and the focal
    /// length model when `config` asks for one.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::Inference`] if ONNX Runtime or a model cannot
    /// be loaded, or a model's inputs and outputs do not suit dp2.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    ///
    /// let session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// println!("{}", session.execution_provider());
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn load(config: &DepthPro2Config) -> Result<Self, DepthError> {
        let env = shared_ort_environment(ort_dylib_path(config), &config.provider_libraries)?;
        let (session, execution_provider, device_memory) =
            build_session(&env, &config.model_path, config)?;
        let spec = parse_session_spec(&session)?;
        let focal_model = match &config.focal_length {
            FocalLengthPolicy::EstimateWithModel(path) => {
                Some(load_focal_session(&env, path, config)?)
            }
            FocalLengthPolicy::FixedPx(_) | FocalLengthPolicy::HorizontalFovDegrees(_) => None,
        };
        let state_memory = match config.state_memory {
            StateMemory::Device => device_memory.info(),
            StateMemory::Host => None,
        };
        let state = StreamState::new(&spec.state_specs, state_memory)?;

        info!(
            model = %config.model_path.display(),
            model_width = spec.input_dimensions.width(),
            model_height = spec.input_dimensions.height(),
            streaming = spec.is_streaming(),
            state_tensors = spec.state_specs.len(),
            state_in_device_memory = state.is_in_device_memory(),
            %execution_provider,
            "loaded Depth Pro 2 ONNX model"
        );

        Ok(Self {
            _env: env,
            session,
            spec,
            execution_provider,
            device_memory,
            focal_model,
            state,
            output_allocator: None,
        })
    }

    /// The execution provider that runs the model.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    ///
    /// let session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// let _provider = session.execution_provider();
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub const fn execution_provider(&self) -> ExecutionProvider {
        self.execution_provider
    }

    /// The model's inputs and outputs.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    ///
    /// let session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// let _dims = session.graph_spec().input_dimensions;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub const fn graph_spec(&self) -> &GraphSpec {
        &self.spec
    }

    /// The input size of the focal length model, or `None` when none is
    /// loaded.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    ///
    /// let session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// assert_eq!(session.focal_model_input(), None);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub fn focal_model_input(&self) -> Option<Dimensions> {
        self.focal_model
            .as_ref()
            .map(|focal| focal.input_dimensions)
    }

    /// Runs the model on `pixels`, a 1x3xHxW tensor at the model's input
    /// size. `focal_length_px`, at the model's input size, goes to a graph
    /// that takes the focal length as an input.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::Inference`] if ONNX Runtime fails, and
    /// [`DepthError::LengthMismatch`] if the depth has the wrong size.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    /// use ndarray::Array4;
    ///
    /// let mut session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let depth = session.infer(&pixels.view(), Some(500.0))?;
    /// assert_eq!(depth.values_meters.len(), 640 * 480);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        self.run(pixels, focal_length_px, |_| Ok(()))
    }

    /// Runs the model on `pixels` as [`DepthSession::infer`] does, and
    /// passes the depth to `read` where ONNX Runtime left it, so a caller
    /// that writes the depth elsewhere makes one copy and not two. Returns
    /// what `read` returned, and the focal length in pixels at the model's
    /// input size when the graph estimates it.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DepthSession::infer`], and of
    /// [`DepthSession::infer_in_device_memory`] for a tensor in device
    /// memory.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession, ModelInput};
    /// use ndarray::Array4;
    ///
    /// let mut session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let (nearest, _focal) =
    ///     session.infer_from(ModelInput::Host(&pixels.view()), Some(500.0), |depth| {
    ///         depth.iter().copied().fold(f32::INFINITY, f32::min)
    ///     })?;
    /// assert!(nearest > 0.0);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn infer_from<T>(
        &mut self,
        pixels: ModelInput<'_>,
        focal_length_px: Option<f32>,
        read: impl FnOnce(&[f32]) -> T,
    ) -> Result<(T, Option<f32>), DepthError> {
        let input = self.pixel_input(pixels)?;
        self.run_input(input, focal_length_px, |_| Ok(()), Read(read))
    }

    /// Runs the model on `pixels`, a tensor of the model's input size in the
    /// memory of the device that runs the session, as [`DepthSession::infer`]
    /// does. The provider reads the tensor where it is, without a copy.
    ///
    /// # Errors
    ///
    /// Returns a [`DepthError`] for a session on a built-in GPU provider, when
    /// `pixels` does not have the input's size, and when the model cannot
    /// run.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::ptr::NonNull;
    ///
    /// use dp2_depth::{DepthPro2Config, DepthSession, DeviceTensor, ExecutionProviderPreference};
    ///
    /// let config = DepthPro2Config {
    ///     execution_provider: ExecutionProviderPreference::Cpu,
    ///     ..DepthPro2Config::new("model.onnx")
    /// };
    /// let mut session = DepthSession::load(&config)?;
    /// let mut pixels = vec![0.0f32; 3 * 480 * 640];
    /// let pointer = NonNull::new(pixels.as_mut_ptr().cast()).ok_or("null pointer")?;
    /// // SAFETY: host memory for a session on the CPU provider, which nothing
    /// // writes while the session runs.
    /// let tensor = unsafe { DeviceTensor::new(pointer, pixels.len()) };
    /// let depth = session.infer_in_device_memory(&tensor, Some(500.0))?;
    /// assert_eq!(depth.values_meters.len(), 640 * 480);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn infer_in_device_memory(
        &mut self,
        pixels: &DeviceTensor,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        let (values_meters, focal_length_px) =
            self.infer_from(ModelInput::Device(pixels), focal_length_px, shared)?;
        Ok(RawDepth {
            values_meters,
            focal_length_px,
        })
    }

    /// Runs the model on `pixels` and makes it write the depth into `depth`,
    /// a tensor in the memory of the device that runs the session with one
    /// value for each pixel of the model's input. The depth is not copied
    /// into host memory. Returns the focal length in pixels at the model's
    /// input size, when the graph estimates it.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DepthSession::infer_in_device_memory`], and
    /// [`DepthError::Inference`] when the model does not declare its depth
    /// output as `f32` values of the input's size.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::ptr::NonNull;
    ///
    /// use dp2_depth::{
    ///     DepthPro2Config, DepthSession, DeviceTensor, ExecutionProviderPreference, ModelInput,
    /// };
    /// use ndarray::Array4;
    ///
    /// let config = DepthPro2Config {
    ///     execution_provider: ExecutionProviderPreference::Cpu,
    ///     ..DepthPro2Config::new("model.onnx")
    /// };
    /// let mut session = DepthSession::load(&config)?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let mut depth = vec![0.0f32; 480 * 640];
    /// let pointer = NonNull::new(depth.as_mut_ptr().cast()).ok_or("null pointer")?;
    /// // SAFETY: host memory for a session on the CPU provider, which nothing
    /// // else uses while the session runs.
    /// let mut output = unsafe { DeviceTensor::new(pointer, depth.len()) };
    /// session.infer_into(ModelInput::Host(&pixels.view()), &mut output, Some(500.0))?;
    /// assert!(depth.iter().all(|metres| *metres > 0.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[expect(
        unsafe_code,
        reason = "ort takes a preallocated output only as an owned tensor, so the tensor cannot borrow the device tensor that it writes"
    )]
    pub fn infer_into(
        &mut self,
        pixels: ModelInput<'_>,
        depth: &mut DeviceTensor,
        focal_length_px: Option<f32>,
    ) -> Result<Option<f32>, DepthError> {
        let memory = self.device_memory.info().ok_or(OnnxError::NoDeviceMemory {
            provider: self.execution_provider,
        })?;
        let shape = self.depth_output_shape()?;
        let expected = self.spec.input_dimensions.pixel_count();
        if depth.len() != expected {
            return Err(OnnxError::DeviceTensorLength {
                expected,
                actual: depth.len(),
            }
            .into());
        }
        let output_tensor = |source| OnnxError::Tensor {
            tensor: self.spec.depth_output_name.clone(),
            source,
        };
        let allocator = match self.output_allocator.take() {
            Some(allocator) => allocator,
            None => Allocator::new(&self.session, memory.clone()).map_err(output_tensor)?,
        };
        // SAFETY: the tensor goes into the options and the outputs of one
        // run, and `run_input` drops both before it returns, while `depth`
        // is still borrowed.
        let tensor = unsafe { depth.as_output(&allocator, &memory, &shape) };
        self.output_allocator = Some(allocator);
        let tensor = tensor.map_err(output_tensor)?;
        let input = self.pixel_input(pixels)?;
        let ((), focal_length_px) =
            self.run_input(input, focal_length_px, |_| Ok(()), Written(Some(tensor)))?;
        Ok(focal_length_px)
    }

    /// The shape that the model declares for its depth output, when it is a
    /// tensor of `f32` values with one value for each pixel of the input.
    fn depth_output_shape(&self) -> Result<Vec<i64>, OnnxError> {
        let name = &self.spec.depth_output_name;
        let values = i64::try_from(self.spec.input_dimensions.pixel_count()).ok();
        self.session
            .outputs()
            .iter()
            .find(|output| output.name() == name)
            .and_then(|output| match output.dtype() {
                ValueType::Tensor {
                    ty: TensorElementType::Float32,
                    shape,
                    ..
                } => Some(shape.to_vec()),
                _ => None,
            })
            .filter(|shape| {
                shape.iter().all(|&dimension| dimension > 0)
                    && Some(shape.iter().product::<i64>()) == values
            })
            .ok_or_else(|| OnnxError::NoDeviceOutput {
                output: name.clone(),
            })
    }

    /// `pixels` as the model's `pixel_values` input.
    fn pixel_input<'a>(&self, pixels: ModelInput<'a>) -> Result<SessionInputValue<'a>, DepthError> {
        let named = |source| OnnxError::Tensor {
            tensor: "pixel_values".into(),
            source,
        };
        let pixels = match pixels {
            ModelInput::Host(pixels) => {
                let tensor = TensorRef::from_array_view(pixels.view()).map_err(named)?;
                return Ok(SessionInputValue::from(tensor));
            }
            ModelInput::Device(pixels) => pixels,
        };
        let memory = self.device_memory.info().ok_or(OnnxError::NoDeviceMemory {
            provider: self.execution_provider,
        })?;
        let dims = self.spec.input_dimensions;
        let expected = 3 * dims.pixel_count();
        if pixels.len() != expected {
            return Err(OnnxError::DeviceTensorLength {
                expected,
                actual: pixels.len(),
            }
            .into());
        }
        let shape = [1, 3, i64::from(dims.height()), i64::from(dims.width())];
        let tensor = pixels.as_input(&memory, shape).map_err(named)?;
        Ok(SessionInputValue::from(tensor))
    }

    /// Runs the model on `pixels` in host memory, passes the outputs to
    /// `inspect_outputs`, and returns the depth.
    fn run(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
        inspect_outputs: impl FnOnce(&SessionOutputs<'_>) -> Result<(), DepthError>,
    ) -> Result<RawDepth, DepthError> {
        let input = self.pixel_input(ModelInput::Host(pixels))?;
        let (values_meters, focal_length_px) =
            self.run_input(input, focal_length_px, inspect_outputs, Read(shared))?;
        Ok(RawDepth {
            values_meters,
            focal_length_px,
        })
    }

    /// Runs the model with `pixel_input` as its `pixel_values`, passes the
    /// outputs to `inspect_outputs` and the depth to `depth`, and returns
    /// what `depth` made of it with the focal length that the graph
    /// estimated.
    fn run_input<D: TakeDepth>(
        &mut self,
        pixel_input: SessionInputValue<'_>,
        focal_length_px: Option<f32>,
        inspect_outputs: impl FnOnce(&SessionOutputs<'_>) -> Result<(), DepthError>,
        mut depth: D,
    ) -> Result<(D::Taken, Option<f32>), DepthError> {
        let selector = self
            .state
            .preallocate(&self.session, OutputSelector::default());
        let depth_tensor = depth.preallocated();
        let run_options = if self.state.writes_device_memory() || depth_tensor.is_some() {
            let selector = match depth_tensor {
                Some(tensor) => selector.preallocate(self.spec.depth_output_name.clone(), tensor),
                None => selector,
            };
            let options =
                RunOptions::new().map_err(|source| OnnxError::Run(OnnxModel::Depth, source))?;
            Some(options.with_outputs(selector))
        } else {
            None
        };
        let mut inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + self.spec.state_specs.len());
        inputs.push(("pixel_values".to_string(), pixel_input));

        if self.spec.focal == GraphFocal::Input
            && let Some(f_px_model) = focal_length_px
        {
            let f_tensor =
                Tensor::from_array(Array1::from_vec(vec![f_px_model])).map_err(|source| {
                    OnnxError::Tensor {
                        tensor: "f_px".into(),
                        source,
                    }
                })?;
            inputs.push(("f_px".to_string(), SessionInputValue::from(f_tensor)));
        }

        for (name, value) in self.state.inputs() {
            inputs.push((name.to_owned(), SessionInputValue::from(value)));
        }

        let ran = match &run_options {
            Some(options) => self.session.run_with_options(inputs, options),
            None => self.session.run(inputs),
        };
        let mut outputs = ran.map_err(|source| OnnxError::Run(OnnxModel::Depth, source))?;
        inspect_outputs(&outputs)?;

        let depth_val = outputs
            .get(self.spec.depth_output_name.as_str())
            .ok_or_else(|| OnnxError::MissingOutput {
                model: OnnxModel::Depth,
                output: self.spec.depth_output_name.clone(),
            })?;
        let expected = self.spec.input_dimensions.pixel_count();
        let depth = depth.take(depth_val, expected)?;

        let focal_length_px = if let GraphFocal::Output(focal_name) = &self.spec.focal {
            let focal_val =
                outputs
                    .get(focal_name.as_str())
                    .ok_or_else(|| OnnxError::MissingOutput {
                        model: OnnxModel::Depth,
                        output: focal_name.clone(),
                    })?;
            Some(extract_scalar_f32(focal_val, OnnxModel::Depth)?)
        } else {
            None
        };

        self.state.advance(&mut outputs)?;

        Ok((depth, focal_length_px))
    }

    /// Runs the model on `pixels` as [`DepthSession::infer`] does, and raises
    /// each entry of `magnitudes` to the largest magnitude of the output with
    /// that name, adding entries for outputs that it lacks. A magnitude that
    /// is not a number stays not a number. Calibration runs a model whose
    /// intermediate tensors are exposed as outputs.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DepthSession::infer`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::collections::BTreeMap;
    ///
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    /// use ndarray::Array4;
    ///
    /// let mut session = DepthSession::load(&DepthPro2Config::new("exposed.onnx"))?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let mut magnitudes = BTreeMap::new();
    /// session.calibrate(&pixels.view(), Some(500.0), &mut magnitudes)?;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn calibrate(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
        magnitudes: &mut BTreeMap<String, f32>,
    ) -> Result<RawDepth, DepthError> {
        self.run(pixels, focal_length_px, |outputs| {
            for (name, value) in outputs {
                let Ok((_, values)) = value.try_extract_tensor::<f32>() else {
                    continue;
                };
                let largest = values
                    .iter()
                    .fold(0.0_f32, |largest, &value| larger_magnitude(largest, value));
                magnitudes
                    .entry(name.to_owned())
                    .and_modify(|recorded| *recorded = larger_magnitude(*recorded, largest))
                    .or_insert(largest);
            }
            Ok(())
        })
    }

    /// Runs the reference frame and feeds its exposed activations into
    /// `probe`. Each entry in `errors` is updated with the largest relative
    /// peak error measured for that output.
    ///
    /// # Errors
    ///
    /// Returns an error if either graph fails or a required output is missing.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{ActivationProbe, DepthPro2Config, DepthSession};
    /// use ndarray::Array4;
    ///
    /// let mut reference = DepthSession::load(&DepthPro2Config::new("exposed.onnx"))?;
    /// let mut probe = ActivationProbe::load(&DepthPro2Config::new("probes.onnx"))?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let mut errors = [("val_252", 0.0)];
    /// reference.measure_activations(&pixels.view(), None, &mut probe, &mut errors)?;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn measure_activations(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
        probe: &mut ActivationProbe,
        errors: &mut [(&str, f64)],
    ) -> Result<(), DepthError> {
        self.run(pixels, focal_length_px, |outputs| {
            probe.compare(outputs, errors)
        })?;
        Ok(())
    }

    /// Runs the focal length model on `pixels`, a 1x3xHxW tensor at
    /// [`DepthSession::focal_model_input`], and returns the focal length in
    /// pixels at that size, or `None` when no focal length model is loaded.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::Inference`] if ONNX Runtime fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    /// use ndarray::Array4;
    ///
    /// let mut session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 384, 384));
    /// assert_eq!(session.estimate_focal_length(&pixels.view())?, None);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, DepthError> {
        let Some(focal) = &mut self.focal_model else {
            return Ok(None);
        };
        let pixel_val =
            TensorRef::from_array_view(pixels.view()).map_err(|source| OnnxError::Tensor {
                tensor: "pixel_values".into(),
                source,
            })?;
        let outputs = focal
            .session
            .run(vec![(
                "pixel_values".to_string(),
                SessionInputValue::from(pixel_val),
            )])
            .map_err(|source| OnnxError::Run(OnnxModel::FocalLength, source))?;
        let out_val =
            outputs
                .get(focal.output_name.as_str())
                .ok_or_else(|| OnnxError::MissingOutput {
                    model: OnnxModel::FocalLength,
                    output: focal.output_name.clone(),
                })?;
        Ok(Some(extract_scalar_f32(out_val, OnnxModel::FocalLength)?))
    }

    /// Where the session keeps a streaming graph's temporal state. A session
    /// that was asked for [`StateMemory::Device`] reports
    /// [`StateMemory::Host`] when it cannot describe or allocate its device's
    /// memory.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession, StateMemory};
    ///
    /// let config = DepthPro2Config {
    ///     state_memory: StateMemory::Host,
    ///     ..DepthPro2Config::new("model.onnx")
    /// };
    /// let session = DepthSession::load(&config)?;
    /// assert_eq!(session.state_memory(), StateMemory::Host);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub const fn state_memory(&self) -> StateMemory {
        if self.state.is_in_device_memory() {
            StateMemory::Device
        } else {
            StateMemory::Host
        }
    }

    /// Forgets the temporal state of a streaming graph.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession};
    ///
    /// let mut session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// session.reset();
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn reset(&mut self) {
        self.state.reset();
    }
}

/// Where an estimator gets the camera's focal length.
enum FocalSource {
    /// A focal length in pixels that the user gave.
    Fixed(f32),
    /// A horizontal field of view in degrees, from which the focal length
    /// follows for each frame's width.
    Fov(f32),
    /// The session's focal length model, which runs once on the first frame
    /// after a reset.
    Model { cached: Option<f32> },
}

/// How long each stage of one depth estimate took.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimings {
    /// Turning the frame into the model's input tensor.
    pub preprocess: Duration,
    /// Running the model in the session, which for a session in another
    /// process includes passing the tensors to it and back.
    pub inference: Duration,
}

/// Depth Pro 2 estimator backed by ONNX Runtime (`ort`) dynamic loading. It
/// turns each frame into the model's input tensor and runs the model in a
/// [`TensorSession`]. The depth map that it returns has the size of the
/// model's input, and its focal length is in pixels of the frame.
pub struct OnnxDepthPro2Estimator<S = DepthSession> {
    session: S,
    focal: FocalSource,
    preprocessing: Preprocessing,
    output: DepthOutput,
    /// The size of the frames that the session was last asked to fit.
    fitted_frames: Option<Dimensions>,
    last_timings: Option<StageTimings>,
}

impl OnnxDepthPro2Estimator {
    /// Loads the ONNX Runtime library and Depth Pro 2 model specified by
    /// `config`.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::Inference`] if the ONNX Runtime shared library or
    /// model file cannot be loaded, or if the model's input/output
    /// signature is incompatible.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, OnnxDepthPro2Estimator};
    ///
    /// let config = DepthPro2Config::new("models/model_stream4.onnx");
    /// let _estimator = OnnxDepthPro2Estimator::from_config(&config)?;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn from_config(config: &DepthPro2Config) -> Result<Self, DepthError> {
        Ok(Self::with_session(
            DepthSession::load(config)?,
            &config.focal_length,
        ))
    }
}

impl<S: TensorSession> OnnxDepthPro2Estimator<S> {
    /// An estimator that runs the model in `session` and finds the camera's
    /// focal length as `focal_length` says.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, DepthSession, FocalLengthPolicy, OnnxDepthPro2Estimator};
    ///
    /// let session = DepthSession::load(&DepthPro2Config::new("model.onnx"))?;
    /// let _estimator =
    ///     OnnxDepthPro2Estimator::with_session(session, &FocalLengthPolicy::FixedPx(500.0));
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub fn with_session(session: S, focal_length: &FocalLengthPolicy) -> Self {
        let focal = match focal_length {
            FocalLengthPolicy::FixedPx(f_px) => FocalSource::Fixed(*f_px),
            FocalLengthPolicy::HorizontalFovDegrees(fov) => FocalSource::Fov(*fov),
            FocalLengthPolicy::EstimateWithModel(_) => FocalSource::Model { cached: None },
        };
        Self {
            session,
            focal,
            preprocessing: Preprocessing::detect(),
            output: DepthOutput::detect(),
            fitted_frames: None,
            last_timings: None,
        }
    }

    /// How long each stage of the latest successful estimate took, or `None`
    /// before the first one.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, OnnxDepthPro2Estimator};
    ///
    /// let estimator = OnnxDepthPro2Estimator::from_config(&DepthPro2Config::new("model.onnx"))?;
    /// assert_eq!(estimator.last_timings(), None);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub const fn last_timings(&self) -> Option<StageTimings> {
        self.last_timings
    }

    /// Returns the ONNX Runtime execution provider that runs this model.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, OnnxDepthPro2Estimator};
    ///
    /// let estimator = OnnxDepthPro2Estimator::from_config(&DepthPro2Config::new("model.onnx"))?;
    /// let _provider = estimator.active_execution_provider();
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub fn active_execution_provider(&self) -> ExecutionProvider {
        self.session.execution_provider()
    }

    /// Returns the parsed ONNX graph specification for the loaded model.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, OnnxDepthPro2Estimator};
    ///
    /// let estimator = OnnxDepthPro2Estimator::from_config(&DepthPro2Config::new("model.onnx"))?;
    /// let _dims = estimator.graph_spec().input_dimensions;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub fn graph_spec(&self) -> &GraphSpec {
        self.session.graph_spec()
    }

    fn resolve_focal_length_for_input(&mut self, frame: &VideoFrame) -> Result<f32, DepthError> {
        let input_width = frame.dimensions().width();
        match &mut self.focal {
            FocalSource::Fixed(f_px) => {
                if !f_px.is_finite() || *f_px <= 0.0 {
                    return Err(DepthError::InvalidFocalLength {
                        focal_length_px: *f_px,
                    });
                }
                Ok(*f_px)
            }
            FocalSource::Fov(fov) => focal_length_from_fov(input_width, *fov),
            FocalSource::Model { cached } => {
                if let Some(cached) = cached {
                    return Ok(*cached);
                }
                let Some(focal_input) = self.session.focal_model_input() else {
                    return focal_length_from_fov(input_width, DEFAULT_FOV_DEGREES);
                };
                let tensor = frame_to_nchw_f32(frame, focal_input)?;
                let Some(model_f_px) = self.session.estimate_focal_length(&tensor.view())? else {
                    return focal_length_from_fov(input_width, DEFAULT_FOV_DEGREES);
                };
                let input_f_px = scale_focal_length(model_f_px, focal_input.width(), input_width);
                *cached = Some(input_f_px);
                debug!(
                    focal_length_px = input_f_px,
                    "estimated camera focal length"
                );
                Ok(input_f_px)
            }
        }
    }
}

impl<S: TensorSession> OnnxDepthPro2Estimator<S> {
    /// Makes the estimator return every depth map in host memory, also when
    /// its session could leave the depth in a buffer on the GPU. The
    /// benchmark uses this to measure what the buffer saves.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{DepthPro2Config, OnnxDepthPro2Estimator};
    ///
    /// let estimator = OnnxDepthPro2Estimator::from_config(&DepthPro2Config::new("model.onnx"))?
    ///     .with_depth_in_host_memory();
    /// # let _ = estimator;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub fn with_depth_in_host_memory(mut self) -> Self {
        self.output = DepthOutput::host();
        self
    }
}

impl<S: TensorSession> DepthEstimator for OnnxDepthPro2Estimator<S> {
    fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
        if self.fitted_frames.replace(frame.dimensions()) != Some(frame.dimensions())
            && let Err(err) = self.session.fit(frame.dimensions())
        {
            warn!(error = %err, "the model keeps its grid, because the session could not fit it to the frames");
        }
        let model_dims = self.session.graph_spec().input_dimensions;
        let _span = info_span!(
            "depth_pro_2_infer",
            input_width = frame.dimensions().width(),
            input_height = frame.dimensions().height(),
            model_width = model_dims.width(),
            model_height = model_dims.height()
        )
        .entered();

        let input_dims = frame.dimensions();
        // The focal length needs `&mut self`, so it comes before the input
        // tensor, which borrows the GPU pass.
        let input_f_px = if self.session.graph_spec().focal == GraphFocal::Input {
            Some(self.resolve_focal_length_for_input(frame)?)
        } else {
            None
        };
        let model_f_px =
            input_f_px.map(|f_px| scale_focal_length(f_px, input_dims.width(), model_dims.width()));

        let shared = self.session.reads_shared_tensors();
        let started = Instant::now();
        let pixel_values = self.preprocessing.pixel_values(frame, model_dims, shared)?;
        let preprocessed = Instant::now();
        let (values, model_focal_px) =
            self.output
                .infer(&mut self.session, &pixel_values, model_f_px)?;
        let inferred = Instant::now();

        let resolved_focal_px = match (input_f_px, model_focal_px) {
            (Some(f_px), _) => f_px,
            (None, Some(model_f_px)) => {
                scale_focal_length(model_f_px, model_dims.width(), input_dims.width())
            }
            (None, None) => focal_length_from_fov(input_dims.width(), DEFAULT_FOV_DEGREES)?,
        };

        let timings = StageTimings {
            preprocess: preprocessed.duration_since(started),
            inference: inferred.duration_since(preprocessed),
        };
        debug!(
            preprocess_ms = timings.preprocess.as_secs_f64() * 1_000.0,
            inference_ms = timings.inference.as_secs_f64() * 1_000.0,
            "estimated depth"
        );
        self.last_timings = Some(timings);
        match values {
            DepthValues::Host(values) => {
                DepthMap::from_shared(model_dims, values, resolved_focal_px)
            }
            DepthValues::Device(depth) => DepthMap::on_device(model_dims, depth, resolved_focal_px),
        }
    }

    fn reset(&mut self) {
        if let FocalSource::Model { cached } = &mut self.focal {
            *cached = None;
        }
        self.session.reset();
    }

    fn release(&mut self) {
        self.session.release();
    }
}

static SHARED_ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

/// Loads the ONNX Runtime library and the execution provider plugins that
/// `config` lists, unless an estimator or an earlier call has loaded them.
///
/// A process can contain only one `libstdc++`. A Vulkan driver from another
/// build of the system can bring an older one into the process, and ONNX
/// Runtime then fails to load. A program that opens Vulkan therefore calls
/// this first.
///
/// # Errors
///
/// Returns [`DepthError::Inference`] if the library cannot be loaded or its
/// environment cannot be created.
///
/// # Examples
///
/// ```no_run
/// use dp2_depth::{DepthPro2Config, load_onnx_runtime};
///
/// load_onnx_runtime(&DepthPro2Config::new("models/model_stream4.onnx"))?;
/// # Ok::<(), dp2_core::DepthError>(())
/// ```
pub fn load_onnx_runtime(config: &DepthPro2Config) -> Result<(), DepthError> {
    shared_ort_environment(ort_dylib_path(config), &config.provider_libraries).map(drop)
}

/// The ONNX Runtime library that `config` specifies, or the platform's
/// default name.
fn ort_dylib_path(config: &DepthPro2Config) -> &Path {
    config
        .ort_dylib_path
        .as_deref()
        .unwrap_or_else(|| Path::new(default_ort_dylib_name()))
}

/// The process's ONNX Runtime environment. Creating it registers the
/// provider plugin libraries, so the first configuration's libraries apply to
/// every session.
fn shared_ort_environment(
    dylib_path: &Path,
    configured_libraries: &[PathBuf],
) -> Result<Environment, DepthError> {
    let mut guard = SHARED_ORT_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }

    let env = ort::init_from(dylib_path)
        .map_err(|source| OnnxError::RuntimeLibrary {
            path: dylib_path.to_path_buf(),
            source,
        })?
        .with_name("dp2")
        .with_telemetry(false)
        .build()
        .map_err(OnnxError::Environment)?;
    for library in provider_libraries(configured_libraries, dylib_path, Path::is_file) {
        match env.register_ep_library(&library.name, &library.path) {
            Ok(()) => info!(
                library = %library.path.display(),
                "registered an execution provider plugin library"
            ),
            Err(err) => warn!(
                library = %library.path.display(),
                error = %err,
                "could not register an execution provider plugin library"
            ),
        }
    }
    for device in env.devices() {
        let hardware = device.hardware_device();
        debug!(
            execution_provider = device.ep().unwrap_or("unknown"),
            vendor = hardware.vendor().unwrap_or("unknown"),
            device_type = ?hardware.ty(),
            pci_address = reported_pci_address(&device).map(|address| address.to_string()),
            "ONNX Runtime offers an execution provider device"
        );
    }

    *guard = Some(env.clone());
    Ok(env)
}

/// A device that a plugin library reports as a GPU, for a provider that dp2
/// knows, on the GPU at `vulkan`.
fn plugin_gpu(
    env: &Environment,
    vulkan: Option<PciAddress>,
) -> Option<(ExecutionProvider, Device<'_>)> {
    let gpus: Vec<(ExecutionProvider, Device<'_>)> = env
        .devices()
        .filter_map(|device| {
            let provider = device.ep().ok().and_then(plugin_provider)?;
            (device.hardware_device().ty() == DeviceType::GPU).then_some((provider, device))
        })
        .collect();
    let index = choose_logged(gpus.iter().map(|(_, device)| device), vulkan)?;
    gpus.into_iter().nth(index)
}

/// A device that a plugin library offers for `wanted`, on the GPU at
/// `vulkan`.
fn plugin_device(
    env: &Environment,
    wanted: ExecutionProvider,
    vulkan: Option<PciAddress>,
) -> Option<Device<'_>> {
    let devices: Vec<Device<'_>> = env
        .devices()
        .filter(|device| device.ep().ok().and_then(plugin_provider) == Some(wanted))
        .collect();
    let index = choose_logged(devices.iter(), vulkan)?;
    devices.into_iter().nth(index)
}

/// Chooses one of `devices` with [`choose_device`], and logs when it
/// chooses none of them.
fn choose_logged<'a, 'e: 'a>(
    devices: impl Iterator<Item = &'a Device<'e>>,
    vulkan: Option<PciAddress>,
) -> Option<usize> {
    let addresses: Vec<Option<PciAddress>> = devices.map(reported_pci_address).collect();
    let index = choose_device(&addresses, vulkan);
    if index.is_none() && !addresses.is_empty() {
        info!(
            vulkan = vulkan.map(|address| address.to_string()),
            plugin_devices = ?addresses.iter().map(|address| address.map(|a| a.to_string())).collect::<Vec<_>>(),
            "no plugin device is on dp2's GPU, so a built-in provider runs inference"
        );
    }
    index
}

/// The PCI address in a device's `pci_bus_id` metadata, which AMD's plugin
/// reports.
#[expect(
    unsafe_code,
    reason = "ort has no accessor for a hardware device's metadata, so only ONNX Runtime's C API can read it"
)]
fn reported_pci_address(device: &Device<'_>) -> Option<PciAddress> {
    let hardware = device.hardware_device();
    let api = ort::api();
    // SAFETY: `hardware` belongs to an environment that outlives this call.
    // ONNX Runtime owns the metadata and its strings, which live as long as
    // the device, and the key is NUL-terminated.
    let value = unsafe {
        let metadata = (api.HardwareDevice_Metadata)(hardware.ptr());
        if metadata.is_null() {
            return None;
        }
        (api.GetKeyValue)(metadata, c"pci_bus_id".as_ptr())
    };
    if value.is_null() {
        return None;
    }
    // SAFETY: the value is a NUL-terminated string that the metadata owns.
    let value = unsafe { CStr::from_ptr(value) };
    value.to_str().ok()?.parse().ok()
}

/// Whether a session builder took a plugin's device, and the memory
/// information that the device reports when it did.
enum PluginDevice {
    Used(ort::session::builder::SessionBuilder, MemoryInfo<'static>),
    Unused(ort::session::builder::SessionBuilder),
}

/// Adds `device` to `builder`, with the options that dp2 gives its provider.
/// On failure, logs why and returns the builder unchanged.
fn with_plugin_device(
    builder: ort::session::builder::SessionBuilder,
    provider: ExecutionProvider,
    device: Device<'_>,
    compiled_model_dir: Option<&Path>,
) -> PluginDevice {
    if let Some(cache) = compiled_model_cache(provider, compiled_model_dir)
        && let Err(err) = std::fs::create_dir_all(&cache)
    {
        warn!(directory = %cache.display(), error = %err, "could not create the compiled model cache");
    }
    let ep_name = device.ep().unwrap_or_default().to_owned();
    let options = plugin_options(provider, &ep_name, compiled_model_dir);
    let memory = device.memory_info(false).to_owned();
    match builder.with_devices([device], Some(&options)) {
        Ok(builder) => {
            info!(execution_provider = %provider, "using a device from an execution provider plugin");
            PluginDevice::Used(builder, memory)
        }
        Err(err) => {
            debug!(
                execution_provider = %provider,
                error = %err,
                "could not use the plugin's device, trying the built-in providers"
            );
            PluginDevice::Unused(err.recover())
        }
    }
}

/// What `Auto` tries in turn until a session is created: a plugin's GPU
/// device, each built-in GPU provider that ONNX Runtime reports as available,
/// and the CPU. `auto_candidates` leaves out the excluded providers, but never
/// the CPU. `OpenVINO` counts as available on machines where it can only
/// use the CPU.
enum AutoCandidate<'e> {
    Plugin(Device<'e>),
    BuiltIn(ort::ep::ExecutionProviderDispatch),
    Cpu,
}

fn auto_candidates<'e>(
    env: &'e Environment,
    vulkan: Option<PciAddress>,
    excluded: &[ExecutionProvider],
) -> Vec<(ExecutionProvider, AutoCandidate<'e>)> {
    use ort::ep::{self, ExecutionProvider as _};

    let built_in = [
        (
            ExecutionProvider::Cuda,
            ep::CUDA::is_available().unwrap_or(false),
            ep::CUDA::default().build(),
        ),
        (
            ExecutionProvider::Migraphx,
            ep::MIGraphX::is_available().unwrap_or(false),
            ep::MIGraphX::default().build(),
        ),
        (
            ExecutionProvider::OpenVino,
            ep::OpenVINO::is_available().unwrap_or(false),
            ep::OpenVINO::default().build(),
        ),
        (
            ExecutionProvider::WebGpu,
            ep::WebGPU::is_available().unwrap_or(false),
            ep::WebGPU::default().build(),
        ),
        (
            ExecutionProvider::CoreMl,
            ep::CoreML::is_available().unwrap_or(false),
            ep::CoreML::default().build(),
        ),
    ];
    plugin_gpu(env, vulkan)
        .map(|(provider, device)| (provider, AutoCandidate::Plugin(device)))
        .into_iter()
        .chain(
            built_in
                .into_iter()
                .filter(|(_, available, _)| *available)
                .map(|(provider, _, dispatch)| (provider, AutoCandidate::BuiltIn(dispatch))),
        )
        .filter(|(provider, _)| !excluded.contains(provider))
        .chain([(ExecutionProvider::Cpu, AutoCandidate::Cpu)])
        .collect()
}

/// Tries `attempt` on each candidate in order and returns the first success
/// with its label, or every failure with its label when no attempt succeeds.
fn first_success<L, C, T, E>(
    candidates: impl IntoIterator<Item = (L, C)>,
    mut attempt: impl FnMut(L, C) -> Result<T, E>,
) -> Result<(L, T), Vec<(L, E)>>
where
    L: Copy,
{
    let mut failures = Vec::new();
    for (label, candidate) in candidates {
        match attempt(label, candidate) {
            Ok(value) => return Ok((label, value)),
            Err(err) => failures.push((label, err)),
        }
    }
    Err(failures)
}

fn cpu_provider() -> ort::ep::ExecutionProviderDispatch {
    ort::ep::CPU::default().with_arena_allocator(true).build()
}

/// Adds the execution providers for `provider`, which the user chose
/// explicitly, to `builder`, and returns how the session will describe its
/// device's memory. The provider comes from a plugin when one offers a device
/// for it, and otherwise from ONNX Runtime's built-in providers.
fn configure_named_provider(
    mut builder: ort::session::builder::SessionBuilder,
    env: &Environment,
    provider: ExecutionProvider,
    compiled_model_dir: Option<&Path>,
    vulkan: Option<PciAddress>,
) -> Result<(ort::session::builder::SessionBuilder, DeviceMemory), DepthError> {
    use ort::ep;

    let built_in = match provider {
        ExecutionProvider::Cpu => {
            let builder = with_providers(builder, provider, [cpu_provider()])?;
            return Ok((builder, DeviceMemory::Host));
        }
        ExecutionProvider::Cuda => ep::CUDA::default().build(),
        ExecutionProvider::Migraphx => ep::MIGraphX::default().build(),
        ExecutionProvider::OpenVino => ep::OpenVINO::default().build(),
        ExecutionProvider::WebGpu => ep::WebGPU::default().build(),
        ExecutionProvider::CoreMl => ep::CoreML::default().build(),
    };
    if let Some(device) = plugin_device(env, provider, vulkan) {
        match with_plugin_device(builder, provider, device, compiled_model_dir) {
            PluginDevice::Used(with_device, memory) => {
                return Ok((with_device, DeviceMemory::Plugin(memory)));
            }
            PluginDevice::Unused(unchanged) => builder = unchanged,
        }
    }
    let builder = with_providers(
        builder,
        provider,
        [built_in.error_on_failure(), cpu_provider()],
    )?;
    Ok((builder, DeviceMemory::Unknown))
}

/// Adds the execution providers for one `Auto` candidate to `builder`, and
/// returns how the session will describe its device's memory.
fn configure_auto_candidate(
    builder: ort::session::builder::SessionBuilder,
    provider: ExecutionProvider,
    candidate: AutoCandidate<'_>,
    compiled_model_dir: Option<&Path>,
) -> Result<(ort::session::builder::SessionBuilder, DeviceMemory), DepthError> {
    match candidate {
        AutoCandidate::Plugin(device) => {
            match with_plugin_device(builder, provider, device, compiled_model_dir) {
                PluginDevice::Used(with_device, memory) => {
                    Ok((with_device, DeviceMemory::Plugin(memory)))
                }
                PluginDevice::Unused(_) => Err(OnnxError::PluginDevice { provider }.into()),
            }
        }
        AutoCandidate::BuiltIn(dispatch) => {
            let builder = with_providers(
                builder,
                provider,
                [dispatch.error_on_failure(), cpu_provider()],
            )?;
            Ok((builder, DeviceMemory::Unknown))
        }
        AutoCandidate::Cpu => {
            let builder = with_providers(builder, provider, [cpu_provider()])?;
            Ok((builder, DeviceMemory::Host))
        }
    }
}

/// Registers `providers` on `builder`, attributing a failure to `provider`.
fn with_providers<const N: usize>(
    builder: ort::session::builder::SessionBuilder,
    provider: ExecutionProvider,
    providers: [ort::ep::ExecutionProviderDispatch; N],
) -> Result<ort::session::builder::SessionBuilder, DepthError> {
    builder.with_execution_providers(providers).map_err(|err| {
        OnnxError::Provider {
            provider,
            source: err.into(),
        }
        .into()
    })
}

/// A session builder with dp2's options and no execution providers.
fn session_builder(
    env: &Environment,
    config: &DepthPro2Config,
) -> Result<ort::session::builder::SessionBuilder, DepthError> {
    let mut builder = Session::builder(env)
        .map_err(OnnxError::SessionBuilder)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|err| OnnxError::SessionOption {
            option: "optimisation level",
            source: err.into(),
        })?;
    if let Some(threads) = config.intra_threads {
        builder = builder
            .with_intra_threads(threads)
            .map_err(|err| OnnxError::SessionOption {
                option: "intra-op thread count",
                source: err.into(),
            })?;
    }
    Ok(builder)
}

fn commit(
    mut builder: ort::session::builder::SessionBuilder,
    model_path: &Path,
) -> Result<Session, DepthError> {
    builder
        .commit_from_file(model_path)
        .map_err(|err| DepthError::LoadFailed {
            path: model_path.to_path_buf(),
            source: ErrorCause::new(err),
        })
}

/// Creates the session for `model_path`, and returns it with its provider and
/// how it describes its device's memory. A provider that the user chose
/// explicitly must create it. With `Auto`, a candidate that cannot create the
/// session gives way to the next, ending with the CPU.
fn build_session(
    env: &Environment,
    model_path: &Path,
    config: &DepthPro2Config,
) -> Result<(Session, ExecutionProvider, DeviceMemory), DepthError> {
    let vulkan = config.gpu_address.or_else(|| {
        LazyGpuContext::shared()
            .get()
            .and_then(|context| context.pci_address())
    });
    let compiled_model_dir = config.compiled_model_dir.as_deref();

    if let Some(provider) = config.execution_provider.named() {
        let (builder, memory) = configure_named_provider(
            session_builder(env, config)?,
            env,
            provider,
            compiled_model_dir,
            vulkan,
        )?;
        return Ok((commit(builder, model_path)?, provider, memory));
    }

    let candidates = auto_candidates(env, vulkan, &config.excluded_providers);
    let created = first_success(candidates, |provider, candidate| {
        let (builder, memory) = configure_auto_candidate(
            session_builder(env, config)?,
            provider,
            candidate,
            compiled_model_dir,
        )?;
        commit(builder, model_path)
            .map(|session| (session, memory))
            .inspect_err(|err| {
                warn!(
                    execution_provider = %provider,
                    error = %err,
                    "the execution provider could not create a session, trying the next one"
                );
            })
    });
    match created {
        Ok((provider, (session, memory))) => Ok((session, provider, memory)),
        Err(mut failures) => Err(failures
            .pop()
            .map_or(DepthError::NoModelLoaded, |(_, err)| err)),
    }
}

/// A session that runs independent operators on activations from a
/// reference model.
pub struct ActivationProbe {
    session: Session,
    output_names: Vec<String>,
}

impl ActivationProbe {
    /// Loads an operator graph on the execution provider in `config`.
    ///
    /// # Errors
    ///
    /// Returns an error if ONNX Runtime or the model cannot load.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_depth::{ActivationProbe, DepthPro2Config};
    ///
    /// let _probe = ActivationProbe::load(&DepthPro2Config::new("probes.onnx"))?;
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn load(config: &DepthPro2Config) -> Result<Self, DepthError> {
        let env = shared_ort_environment(ort_dylib_path(config), &config.provider_libraries)?;
        let (session, _, _) = build_session(&env, &config.model_path, config)?;
        let output_names = session
            .outputs()
            .iter()
            .map(|outlet| outlet.name().to_owned())
            .collect();
        Ok(Self {
            session,
            output_names,
        })
    }

    fn compare(
        &mut self,
        reference: &SessionOutputs<'_>,
        errors: &mut [(&str, f64)],
    ) -> Result<(), DepthError> {
        let inputs = self
            .session
            .inputs()
            .iter()
            .map(|input| {
                let name = input.name();
                Ok((
                    name.to_owned(),
                    SessionInputValue::from(find_activation(reference, name)?),
                ))
            })
            .collect::<Result<Vec<_>, DepthError>>()?;
        let outputs = self
            .session
            .run(inputs)
            .map_err(|source| OnnxError::Run(OnnxModel::Depth, source))?;
        for (index, (name, error)) in errors.iter_mut().enumerate() {
            let output = self
                .output_names
                .get(index)
                .ok_or_else(|| OnnxError::MissingOutput {
                    model: OnnxModel::Depth,
                    output: (*name).to_owned(),
                })?;
            let (expected_shape, expected) = activation(reference, name)?;
            let (actual_shape, actual) = activation(&outputs, output)?;
            let measured = if expected_shape == actual_shape {
                relative_peak_error(expected, actual)
            } else {
                f64::INFINITY
            };
            *error = error.max(measured);
        }
        Ok(())
    }
}

fn find_activation<'a>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
) -> Result<&'a DynValue, DepthError> {
    outputs.get(name).ok_or_else(|| {
        OnnxError::MissingOutput {
            model: OnnxModel::Depth,
            output: name.to_owned(),
        }
        .into()
    })
}

fn activation<'a>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
) -> Result<(&'a Shape, &'a [f32]), DepthError> {
    find_activation(outputs, name)?
        .try_extract_tensor::<f32>()
        .map_err(|source| {
            OnnxError::Tensor {
                tensor: name.to_owned(),
                source,
            }
            .into()
        })
}

fn relative_peak_error(reference: &[f32], actual: &[f32]) -> f64 {
    let mut peak = 0.0_f64;
    let mut error = 0.0_f64;
    for (&expected, &actual) in reference.iter().zip(actual) {
        if !expected.is_finite() || !actual.is_finite() {
            return f64::INFINITY;
        }
        peak = peak.max(f64::from(expected).abs());
        error = error.max((f64::from(actual) - f64::from(expected)).abs());
    }
    error / peak.max(f64::MIN_POSITIVE)
}

/// The larger of two magnitudes, or not a number if either is not a number.
/// [`f32::max`] would drop the not-a-number value.
fn larger_magnitude(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    a.abs().max(b.abs())
}

fn parse_session_spec(session: &Session) -> Result<GraphSpec, DepthError> {
    let inputs: Vec<(String, Vec<i64>, Option<StateDtype>)> = session
        .inputs()
        .iter()
        .map(|outlet| {
            let (shape, dtype) = match outlet.dtype() {
                ValueType::Tensor { ty, shape, .. } => {
                    (shape.iter().copied().collect(), map_element_type(*ty))
                }
                _ => (Vec::new(), None),
            };
            (outlet.name().to_string(), shape, dtype)
        })
        .collect();

    let outputs: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();

    Ok(GraphSpec::from_signatures(&inputs, &outputs)?)
}

fn load_focal_session(
    env: &Environment,
    path: &Path,
    config: &DepthPro2Config,
) -> Result<FocalSession, DepthError> {
    let (session, _, _) = build_session(env, path, config)?;
    let spec = parse_session_spec(&session)?;
    let output_name = match spec.focal {
        GraphFocal::Output(name) => name,
        GraphFocal::Input | GraphFocal::Absent => spec.depth_output_name,
    };

    Ok(FocalSession {
        session,
        input_dimensions: spec.input_dimensions,
        output_name,
    })
}

const fn map_element_type(ty: TensorElementType) -> Option<StateDtype> {
    match ty {
        TensorElementType::Float32 => Some(StateDtype::F32),
        TensorElementType::Float16 => Some(StateDtype::F16),
        TensorElementType::Int64 => Some(StateDtype::I64),
        TensorElementType::Bool => Some(StateDtype::Bool),
        _ => None,
    }
}

/// The model's input tensor for [`DepthSession::infer_from`] and
/// [`DepthSession::infer_into`].
#[derive(Debug, Clone, Copy)]
pub enum ModelInput<'a> {
    /// A 1x3xHxW tensor of the model's input size in host memory.
    Host(&'a ArrayView4<'a, f32>),
    /// A tensor of the model's input size in the memory of the device that
    /// runs the session, which the provider reads where it is.
    Device(&'a DeviceTensor),
}

/// What a run does with the model's depth output.
trait TakeDepth {
    /// What the run returns for the depth.
    type Taken;

    /// The tensor for the model to write the depth into, when the run does
    /// not leave the choice to ONNX Runtime.
    fn preallocated(&mut self) -> Option<Tensor<f32>> {
        None
    }

    /// Takes the depth from the output `value`, which must have `expected`
    /// values.
    fn take(self, value: &DynValue, expected: usize) -> Result<Self::Taken, DepthError>;
}

/// Passes the depth to a function where ONNX Runtime left it.
struct Read<F>(F);

impl<T, F: FnOnce(&[f32]) -> T> TakeDepth for Read<F> {
    type Taken = T;

    fn take(self, value: &DynValue, expected: usize) -> Result<T, DepthError> {
        read_depth(value, expected, self.0)
    }
}

/// Makes the model write the depth into a tensor in device memory, where
/// the caller uses it.
struct Written(Option<Tensor<f32>>);

impl TakeDepth for Written {
    type Taken = ();

    fn preallocated(&mut self) -> Option<Tensor<f32>> {
        self.0.take()
    }

    fn take(self, _value: &DynValue, _expected: usize) -> Result<(), DepthError> {
        Ok(())
    }
}

/// Copies depth values into shared host memory.
fn shared(values: &[f32]) -> Arc<[f32]> {
    Arc::from(values)
}

/// Passes the depth in `value` to `read`. A single-precision output is read
/// where ONNX Runtime left it, and a half-precision output is converted
/// first. The output must have `expected` values.
fn read_depth<T>(
    value: &DynValue,
    expected: usize,
    read: impl FnOnce(&[f32]) -> T,
) -> Result<T, DepthError> {
    let checked = |values: &[f32]| {
        if values.len() != expected {
            return Err(DepthError::LengthMismatch {
                actual: values.len(),
                expected,
            });
        }
        Ok(read(values))
    };
    if let Ok((_, values)) = value.try_extract_tensor::<f32>() {
        return checked(values);
    }
    if let Ok((_, values)) = value.try_extract_tensor::<f16>() {
        let converted: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
        return checked(&converted);
    }
    Err(OnnxError::UnexpectedOutputType {
        model: OnnxModel::Depth,
    }
    .into())
}

fn extract_scalar_f32(value: &DynValue, model: OnnxModel) -> Result<f32, DepthError> {
    if let Ok(arr) = value.try_extract_array::<f32>()
        && let Some(&first) = arr.iter().next()
    {
        return Ok(first);
    }
    if let Ok(arr) = value.try_extract_array::<f16>()
        && let Some(&first) = arr.iter().next()
    {
        return Ok(first.to_f32());
    }
    Err(OnnxError::UnexpectedOutputType { model }.into())
}

#[cfg(test)]
mod tests {
    use dp2_core::PixelFormat;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::depth_output::fakes::{BufferLog, FakeBuffers, Lending};

    /// A session that records how the estimator runs it: by name, and
    /// whether the estimator passed a shared tensor.
    struct RecordingSession {
        spec: GraphSpec,
        reads_shared: bool,
        shared_output: SharedOutput,
        calls: Vec<(&'static str, bool)>,
        /// The frame sizes that the estimator asked the session to fit.
        fits: Vec<Dimensions>,
    }

    /// What a session does with a buffer that the estimator offers it for
    /// the depth.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum SharedOutput {
        /// The session writes no shared tensors.
        Unsupported,
        /// The session writes the depth into the buffer.
        Written,
        /// The session returns the depth in host memory after all.
        Declined,
    }

    impl RecordingSession {
        fn depth(&self) -> RawDepth {
            RawDepth {
                values_meters: vec![1.0; self.spec.input_dimensions.pixel_count()].into(),
                focal_length_px: None,
            }
        }
    }

    impl TensorSession for RecordingSession {
        fn graph_spec(&self) -> &GraphSpec {
            &self.spec
        }

        fn execution_provider(&self) -> ExecutionProvider {
            ExecutionProvider::Cpu
        }

        fn focal_model_input(&self) -> Option<Dimensions> {
            None
        }

        fn infer(
            &mut self,
            _pixels: &ArrayView4<'_, f32>,
            _focal_length_px: Option<f32>,
        ) -> Result<RawDepth, DepthError> {
            self.calls.push(("infer", false));
            Ok(self.depth())
        }

        fn reads_shared_tensors(&self) -> bool {
            self.reads_shared
        }

        fn infer_shared(
            &mut self,
            _pixels: &ArrayView4<'_, f32>,
            shared: Option<SharedTensor<'_>>,
            _focal_length_px: Option<f32>,
        ) -> Result<RawDepth, DepthError> {
            self.calls.push(("infer_shared", shared.is_some()));
            Ok(self.depth())
        }

        fn fit(&mut self, frames: Dimensions) -> Result<(), DepthError> {
            self.fits.push(frames);
            Ok(())
        }

        fn writes_shared_tensors(&self) -> bool {
            self.shared_output != SharedOutput::Unsupported
        }

        fn infer_to_shared(
            &mut self,
            _pixels: &ArrayView4<'_, f32>,
            shared: Option<SharedTensor<'_>>,
            _output: SharedTensor<'_>,
            _focal_length_px: Option<f32>,
        ) -> Result<SharedDepth, DepthError> {
            self.calls.push(("infer_to_shared", shared.is_some()));
            Ok(match self.shared_output {
                SharedOutput::Written => SharedDepth::Written {
                    focal_length_px: None,
                },
                SharedOutput::Unsupported | SharedOutput::Declined => {
                    SharedDepth::Host(self.depth())
                }
            })
        }

        fn estimate_focal_length(
            &mut self,
            _pixels: &ArrayView4<'_, f32>,
        ) -> Result<Option<f32>, DepthError> {
            Ok(None)
        }

        fn reset(&mut self) {}

        fn release(&mut self) {
            self.calls.push(("release", false));
        }
    }

    fn recording_session(reads_shared: bool) -> Result<RecordingSession, DepthError> {
        let inputs = vec![
            (
                "pixel_values".to_string(),
                vec![1, 3, 2, 4],
                Some(StateDtype::F32),
            ),
            ("f_px".to_string(), vec![1], Some(StateDtype::F32)),
        ];
        Ok(RecordingSession {
            spec: GraphSpec::from_signatures(&inputs, &["depth_meters".to_string()])?,
            reads_shared,
            shared_output: SharedOutput::Unsupported,
            calls: Vec::new(),
            fits: Vec::new(),
        })
    }

    #[test]
    fn the_estimator_fits_its_session_once_to_each_run_of_frames_of_one_size()
    -> Result<(), Box<dyn std::error::Error>> {
        LazyGpuContext::set_shared_policy(dp2_gpu::GpuPolicy::Off);
        let mut estimator = OnnxDepthPro2Estimator::with_session(
            recording_session(false)?,
            &FocalLengthPolicy::FixedPx(500.0),
        );
        let (small, large) = (Dimensions::new(4, 2)?, Dimensions::new(8, 4)?);
        let frame = |dimensions: Dimensions| {
            VideoFrame::packed(
                dimensions,
                PixelFormat::Rgb8,
                0,
                0,
                vec![0; dimensions.pixel_count() * 3],
            )
        };

        for dimensions in [small, small, large, large, small] {
            estimator.estimate(&frame(dimensions)?)?;
        }

        assert_eq!(estimator.session.fits, [small, large, small]);
        Ok(())
    }

    /// An estimator for 4x2 frames whose session treats an offered buffer as
    /// `shared_output` says, with fake buffers that behave as `lending`
    /// says, and the log of what the estimator did with the buffers.
    fn estimator_with_buffers(
        shared_output: SharedOutput,
        lending: Lending,
    ) -> Result<
        (OnnxDepthPro2Estimator<RecordingSession>, Arc<BufferLog>),
        Box<dyn std::error::Error>,
    > {
        LazyGpuContext::set_shared_policy(dp2_gpu::GpuPolicy::Off);
        let session = RecordingSession {
            shared_output,
            ..recording_session(false)?
        };
        let mut estimator =
            OnnxDepthPro2Estimator::with_session(session, &FocalLengthPolicy::FixedPx(500.0));
        let (buffers, log) = FakeBuffers::new(lending)?;
        estimator.output = DepthOutput::with(Box::new(buffers));
        Ok((estimator, log))
    }

    /// What one frame did: whether its depth map is on the device, the
    /// depth of each pixel in metres, the session's calls, and how often the
    /// estimator asked for a buffer and gave one back.
    #[derive(Debug, PartialEq)]
    struct Estimated {
        on_device: bool,
        metres: f32,
        calls: Vec<(&'static str, bool)>,
        buffers: (usize, usize),
    }

    #[rstest]
    #[case::the_session_writes_the_buffer(
        SharedOutput::Written,
        Lending::Lends,
        Estimated { on_device: true, metres: 2.0, calls: vec![("infer_to_shared", false)], buffers: (1, 1) }
    )]
    #[case::the_session_declines_the_buffer(
        SharedOutput::Declined,
        Lending::Lends,
        Estimated { on_device: false, metres: 1.0, calls: vec![("infer_to_shared", false)], buffers: (1, 1) }
    )]
    #[case::the_session_writes_no_shared_tensors(
        SharedOutput::Unsupported,
        Lending::Lends,
        Estimated { on_device: false, metres: 1.0, calls: vec![("infer_shared", false)], buffers: (0, 0) }
    )]
    #[case::every_buffer_is_in_use(
        SharedOutput::Written,
        Lending::Exhausted,
        Estimated { on_device: false, metres: 1.0, calls: vec![("infer_shared", false)], buffers: (1, 0) }
    )]
    fn the_estimator_offers_the_session_a_buffer_for_the_depth(
        #[case] shared_output: SharedOutput,
        #[case] lending: Lending,
        #[case] expected: Estimated,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (mut estimator, log) = estimator_with_buffers(shared_output, lending)?;
        let frame =
            VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![0; 24])?;

        let depth = estimator.estimate(&frame)?;

        assert_eq!(
            (
                depth.values_meters(),
                Estimated {
                    on_device: depth.device().is_some(),
                    metres: expected.metres,
                    calls: estimator.session.calls,
                    buffers: log.counts(),
                }
            ),
            (vec![expected.metres; 8].as_slice(), expected)
        );
        Ok(())
    }

    #[test]
    fn the_estimator_stops_offering_buffers_once_they_fail()
    -> Result<(), Box<dyn std::error::Error>> {
        let (mut estimator, log) = estimator_with_buffers(SharedOutput::Written, Lending::Fails)?;
        let frame =
            VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![0; 24])?;

        let on_device = [estimator.estimate(&frame)?, estimator.estimate(&frame)?]
            .map(|depth| depth.device().is_some());

        assert_eq!(
            (on_device, estimator.session.calls, log.counts()),
            (
                [false, false],
                vec![("infer_shared", false), ("infer_shared", false)],
                (1, 0)
            )
        );
        Ok(())
    }

    #[test]
    fn the_estimator_releases_its_session() -> Result<(), Box<dyn std::error::Error>> {
        let mut estimator = OnnxDepthPro2Estimator::with_session(
            recording_session(false)?,
            &FocalLengthPolicy::FixedPx(500.0),
        );

        estimator.release();

        assert_eq!(estimator.session.calls, [("release", false)]);
        Ok(())
    }

    /// Preprocessing on the CPU makes no DMA-BUF, so the session gets the
    /// tensor in host memory whether or not it reads shared tensors.
    #[rstest]
    #[case::reads_shared_tensors(true)]
    #[case::reads_host_tensors(false)]
    fn the_estimator_offers_the_session_a_shared_tensor(
        #[case] reads_shared: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        LazyGpuContext::set_shared_policy(dp2_gpu::GpuPolicy::Off);
        let mut estimator = OnnxDepthPro2Estimator::with_session(
            recording_session(reads_shared)?,
            &FocalLengthPolicy::FixedPx(500.0),
        );
        let frame =
            VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![0; 24])?;

        estimator.estimate(&frame)?;

        assert_eq!(estimator.session.calls, [("infer_shared", false)]);
        Ok(())
    }

    #[test]
    fn the_estimator_returns_depth_at_the_models_size() -> Result<(), Box<dyn std::error::Error>> {
        LazyGpuContext::set_shared_policy(dp2_gpu::GpuPolicy::Off);
        let inputs = vec![
            (
                "pixel_values".to_string(),
                vec![1, 3, 2, 4],
                Some(StateDtype::F32),
            ),
            ("f_px".to_string(), vec![1], Some(StateDtype::F32)),
        ];
        let spec = GraphSpec::from_signatures(&inputs, &["depth_meters".to_string()])?;
        let session = RecordingSession {
            spec,
            reads_shared: false,
            shared_output: SharedOutput::Unsupported,
            calls: Vec::new(),
            fits: Vec::new(),
        };
        let mut estimator =
            OnnxDepthPro2Estimator::with_session(session, &FocalLengthPolicy::FixedPx(500.0));
        let frame =
            VideoFrame::packed(Dimensions::new(8, 4)?, PixelFormat::Rgb8, 0, 0, vec![0; 96])?;

        let depth = estimator.estimate(&frame)?;

        assert_eq!(
            (depth.dimensions(), depth.focal_length_px()),
            (Dimensions::new(4, 2)?, 500.0)
        );
        Ok(())
    }

    #[test]
    fn the_estimator_reports_the_stages_of_its_latest_estimate()
    -> Result<(), Box<dyn std::error::Error>> {
        LazyGpuContext::set_shared_policy(dp2_gpu::GpuPolicy::Off);
        let inputs = vec![(
            "pixel_values".to_string(),
            vec![1, 3, 2, 4],
            Some(StateDtype::F32),
        )];
        let spec = GraphSpec::from_signatures(&inputs, &["depth_meters".to_string()])?;
        let session = RecordingSession {
            spec,
            reads_shared: false,
            shared_output: SharedOutput::Unsupported,
            calls: Vec::new(),
            fits: Vec::new(),
        };
        let mut estimator =
            OnnxDepthPro2Estimator::with_session(session, &FocalLengthPolicy::FixedPx(500.0));
        let frame =
            VideoFrame::packed(Dimensions::new(4, 2)?, PixelFormat::Rgb8, 0, 0, vec![0; 24])?;

        let before = estimator.last_timings();
        estimator.estimate(&frame)?;
        let after = estimator.last_timings();

        assert_eq!((before, after.is_some()), (None, true));
        Ok(())
    }

    #[test]
    fn graph_spec_parses_streaming_fp16_signature() -> Result<(), Box<dyn std::error::Error>> {
        let inputs = vec![
            (
                "pixel_values".to_string(),
                vec![1, 3, 480, 640],
                Some(StateDtype::F32),
            ),
            ("f_px".to_string(), vec![1], Some(StateDtype::F32)),
            ("past_filled".to_string(), vec![4], Some(StateDtype::Bool)),
            (
                "past_k_0".to_string(),
                vec![4, 6, 1200, 64],
                Some(StateDtype::F16),
            ),
        ];
        let outputs = vec![
            "depth_meters".to_string(),
            "present_filled".to_string(),
            "present_k_0".to_string(),
        ];

        let spec = GraphSpec::from_signatures(&inputs, &outputs)?;
        assert_eq!(
            spec,
            GraphSpec {
                input_dimensions: Dimensions::new(640, 480)?,
                focal: GraphFocal::Input,
                state_specs: vec![
                    StateTensorSpec {
                        past_name: "past_filled".into(),
                        present_name: "present_filled".into(),
                        shape: vec![4],
                        dtype: StateDtype::Bool,
                    },
                    StateTensorSpec {
                        past_name: "past_k_0".into(),
                        present_name: "present_k_0".into(),
                        shape: vec![4, 6, 1200, 64],
                        dtype: StateDtype::F16,
                    },
                ],
                depth_output_name: "depth_meters".into(),
            }
        );
        assert!(spec.is_streaming());
        Ok(())
    }

    #[test]
    fn graph_spec_parses_auto_focal_signature() -> Result<(), Box<dyn std::error::Error>> {
        let inputs = vec![(
            "pixel_values".to_string(),
            vec![1, 3, 384, 672],
            Some(StateDtype::F32),
        )];
        let outputs = vec!["depth_meters".to_string(), "f_px".to_string()];

        let spec = GraphSpec::from_signatures(&inputs, &outputs)?;
        assert_eq!(
            spec,
            GraphSpec {
                input_dimensions: Dimensions::new(672, 384)?,
                focal: GraphFocal::Output("f_px".into()),
                state_specs: vec![],
                depth_output_name: "depth_meters".into(),
            }
        );
        assert!(!spec.is_streaming());
        Ok(())
    }

    /// Which candidates are tried, and what the search returns, when each
    /// candidate succeeds or fails as listed.
    #[rstest]
    #[case::the_first_succeeds(&[("MIGraphX", true), ("CPU", true)], &["MIGraphX"], Ok("MIGraphX"))]
    #[case::a_failure_falls_through(
        &[("MIGraphX", false), ("WebGPU", false), ("CPU", true)],
        &["MIGraphX", "WebGPU", "CPU"],
        Ok("CPU")
    )]
    #[case::every_candidate_fails(
        &[("MIGraphX", false), ("CPU", false)],
        &["MIGraphX", "CPU"],
        Err(vec!["MIGraphX", "CPU"])
    )]
    fn auto_selection_falls_back_until_a_session_is_created(
        #[case] candidates: &[(&'static str, bool)],
        #[case] expected_attempts: &[&str],
        #[case] expected: Result<&str, Vec<&str>>,
    ) {
        let mut attempted = Vec::new();
        let outcome = first_success(candidates.iter().copied(), |label, succeeds| {
            attempted.push(label);
            if succeeds { Ok(()) } else { Err(()) }
        })
        .map(|(label, ())| label)
        .map_err(|failures| failures.into_iter().map(|(label, ())| label).collect());

        assert_eq!(
            (outcome, attempted.as_slice()),
            (expected, expected_attempts)
        );
    }

    #[rstest]
    #[case::no_pixel_values(
        vec![("f_px", vec![1])],
        vec!["depth_meters"],
        GraphSpecError::MissingPixelValues
    )]
    #[case::wrong_rank(
        vec![("pixel_values", vec![3, 480, 640])],
        vec!["depth_meters"],
        GraphSpecError::PixelValuesRank(vec![3, 480, 640])
    )]
    #[case::dynamic_size(
        vec![("pixel_values", vec![1, 3, -1, 640])],
        vec!["depth_meters"],
        GraphSpecError::InvalidInputSize { width: 640, height: -1 }
    )]
    #[case::missing_present_output(
        vec![("pixel_values", vec![1, 3, 480, 640]), ("past_k_0", vec![4])],
        vec!["depth_meters"],
        GraphSpecError::MissingPresentOutput {
            input: "past_k_0".into(),
            output: "present_k_0".into(),
        }
    )]
    #[case::no_outputs(vec![("pixel_values", vec![1, 3, 480, 640])], vec![], GraphSpecError::NoOutputs)]
    fn graph_spec_rejects_graphs_that_dp2_cannot_run(
        #[case] inputs: Vec<(&str, Vec<i64>)>,
        #[case] outputs: Vec<&str>,
        #[case] expected: GraphSpecError,
    ) {
        let inputs: Vec<(String, Vec<i64>, Option<StateDtype>)> = inputs
            .into_iter()
            .map(|(name, shape)| (name.to_owned(), shape, Some(StateDtype::F32)))
            .collect();
        let outputs: Vec<String> = outputs.into_iter().map(ToOwned::to_owned).collect();

        assert_eq!(GraphSpec::from_signatures(&inputs, &outputs), Err(expected));
    }
}
