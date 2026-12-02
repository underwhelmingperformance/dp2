// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use dp2_core::DepthError;
use half::f16;
use ndarray::{ArrayD, IxDyn};
use ort::{
    memory::{Allocator, MemoryInfo},
    session::{OutputSelector, Session, SessionOutputs},
    value::{DynTensor, DynValue, Tensor, TensorElementType},
};
use tracing::{debug, warn};

use crate::{
    StateDtype, StateTensorSpec,
    onnx_error::{OnnxError, OnnxModel},
};

/// The temporal state of a streaming graph between frames.
///
/// The graph reads each `past_*` input and writes the matching `present_*`
/// output, which the next frame reads as `past_*`. When the session can
/// describe its device's memory, the graph writes the outputs into tensors
/// that this type allocates there, so the state stays where the next frame
/// reads it. Otherwise ONNX Runtime returns the outputs in host memory and
/// copies them to the device again for the next frame.
pub(crate) struct StreamState {
    specs: Vec<StateTensorSpec>,
    /// The memory of the session's device, while the state is kept there.
    device: Option<MemoryInfo<'static>>,
    /// The value of each `past_*` input for the next frame, by input name.
    past: BTreeMap<String, DynValue>,
    /// Whether `past` is a set of tensors that this type allocated.
    past_is_allocated: bool,
    /// Whether the run in progress writes into such a set.
    writing_allocated: bool,
    /// The allocated sets that no frame reads, each in the order of `specs`.
    /// Two sets exist once two frames have run: the graph reads one and
    /// writes the other.
    spare: Vec<Vec<DynValue>>,
}

impl StreamState {
    /// The state before the first frame: zeros in host memory. `device` is
    /// the memory of the session's device, or `None` to keep the state in
    /// host memory.
    pub(crate) fn new(
        specs: &[StateTensorSpec],
        device: Option<MemoryInfo<'static>>,
    ) -> Result<Self, DepthError> {
        Ok(Self {
            specs: specs.to_vec(),
            device,
            past: zeros(specs)?,
            past_is_allocated: false,
            writing_allocated: false,
            spare: Vec::new(),
        })
    }

    /// Whether the state is kept in the device's memory.
    pub(crate) const fn is_in_device_memory(&self) -> bool {
        self.device.is_some()
    }

    /// The `past_*` inputs of the next run, with their names.
    pub(crate) fn inputs(&self) -> impl Iterator<Item = (&str, &DynValue)> {
        self.past.iter().map(|(name, value)| (name.as_str(), value))
    }

    /// Adds to `selector` what makes the next run of `session` write the
    /// graph's `present_*` outputs into tensors in the device's memory.
    /// Returns `selector` unchanged when the state is kept in host memory.
    ///
    /// If the device's memory cannot be allocated, the state stays in host
    /// memory from then on.
    pub(crate) fn preallocate(
        &mut self,
        session: &Session,
        selector: OutputSelector,
    ) -> OutputSelector {
        self.writing_allocated = false;
        if self.specs.is_empty() {
            return selector;
        }
        let Some(memory) = self.device.as_ref() else {
            return selector;
        };
        let set = self
            .spare
            .pop()
            .map_or_else(|| self.allocate(session, memory), Ok);
        match set {
            Ok(set) => {
                self.writing_allocated = true;
                self.specs
                    .iter()
                    .zip(set)
                    .fold(selector, |selector, (spec, tensor)| {
                        selector.preallocate(spec.present_name.clone(), tensor)
                    })
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "keeping the streaming state in host memory, because the device's memory could not be allocated"
                );
                self.device = None;
                selector
            }
        }
    }

    /// Whether the run in progress writes the state into tensors that
    /// [`StreamState::preallocate`] added.
    pub(crate) const fn writes_device_memory(&self) -> bool {
        self.writing_allocated
    }

    /// One tensor for each state output, in `memory`.
    fn allocate(
        &self,
        session: &Session,
        memory: &MemoryInfo<'static>,
    ) -> ort::Result<Vec<DynValue>> {
        debug!("allocating the streaming state in the device's memory");
        let allocator = Allocator::new(session, memory.clone())?;
        self.specs
            .iter()
            .map(|spec| {
                let element_type = match spec.dtype {
                    StateDtype::F32 => TensorElementType::Float32,
                    StateDtype::F16 => TensorElementType::Float16,
                    StateDtype::I64 => TensorElementType::Int64,
                    StateDtype::Bool => TensorElementType::Bool,
                };
                DynTensor::new(&allocator, element_type, spec.shape.clone())
                    .map(DynTensor::into_dyn)
            })
            .collect()
    }

    /// Takes the `present_*` outputs of a finished run as the state for the
    /// next frame.
    pub(crate) fn advance(&mut self, outputs: &mut SessionOutputs<'_>) -> Result<(), OnnxError> {
        if self.specs.is_empty() {
            return Ok(());
        }
        let mut next = BTreeMap::new();
        for spec in &self.specs {
            let updated =
                outputs
                    .remove(&spec.present_name)
                    .ok_or_else(|| OnnxError::MissingOutput {
                        model: OnnxModel::Depth,
                        output: spec.present_name.clone(),
                    })?;
            next.insert(spec.past_name.clone(), updated);
        }
        let previous = std::mem::replace(&mut self.past, next);
        let written_allocated = std::mem::take(&mut self.writing_allocated);
        if std::mem::replace(&mut self.past_is_allocated, written_allocated) {
            self.keep_spare(previous);
        }
        Ok(())
    }

    /// Forgets the state, so the next frame starts from zeros.
    pub(crate) fn reset(&mut self) {
        let Ok(fresh) = zeros(&self.specs) else {
            return;
        };
        let previous = std::mem::replace(&mut self.past, fresh);
        if std::mem::take(&mut self.past_is_allocated) {
            self.keep_spare(previous);
        }
    }

    /// Keeps an allocated set that no frame reads any more, for a later run
    /// to write into.
    fn keep_spare(&mut self, mut set: BTreeMap<String, DynValue>) {
        let tensors: Vec<DynValue> = self
            .specs
            .iter()
            .filter_map(|spec| set.remove(&spec.past_name))
            .collect();
        if tensors.len() == self.specs.len() {
            self.spare.push(tensors);
        }
    }
}

/// A zero tensor in host memory for each state input, by input name.
fn zeros(specs: &[StateTensorSpec]) -> Result<BTreeMap<String, DynValue>, DepthError> {
    let mut map = BTreeMap::new();
    for spec in specs {
        let value: DynValue = match spec.dtype {
            StateDtype::F32 => Tensor::from_array(ArrayD::<f32>::zeros(IxDyn(&spec.shape)))
                .map_err(|source| OnnxError::Tensor {
                    tensor: spec.past_name.clone(),
                    source,
                })?
                .into_dyn(),
            StateDtype::F16 => {
                Tensor::from_array(ArrayD::<f16>::from_elem(IxDyn(&spec.shape), f16::ZERO))
                    .map_err(|source| OnnxError::Tensor {
                        tensor: spec.past_name.clone(),
                        source,
                    })?
                    .into_dyn()
            }
            StateDtype::I64 => Tensor::from_array(ArrayD::<i64>::zeros(IxDyn(&spec.shape)))
                .map_err(|source| OnnxError::Tensor {
                    tensor: spec.past_name.clone(),
                    source,
                })?
                .into_dyn(),
            StateDtype::Bool => {
                Tensor::from_array(ArrayD::<bool>::from_elem(IxDyn(&spec.shape), false))
                    .map_err(|source| OnnxError::Tensor {
                        tensor: spec.past_name.clone(),
                        source,
                    })?
                    .into_dyn()
            }
        };
        map.insert(spec.past_name.clone(), value);
    }
    Ok(map)
}
