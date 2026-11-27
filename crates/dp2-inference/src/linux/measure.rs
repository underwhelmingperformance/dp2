// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::{BTreeSet, HashMap},
    error::Error,
    os::fd::{AsFd, OwnedFd},
    time::Instant,
};

use dp2_depth::{ActivationProbe, DepthPro2Config, DepthSession, ExecutionProviderPreference};
use dp2_graph::{Model, TensorSummary};
use ndarray::ArrayView4;
use tracing::info;

use super::{
    child::{describe, fd_path, memfd_with},
    slot,
};
use crate::{InferenceServiceError, interface::NodeError};

const BATCH_BYTES: usize = 256 * 1024 * 1024;
const BATCH_NODES: usize = 64;

struct Probe {
    node: String,
    outputs: Vec<String>,
    bytes: usize,
}

pub(super) fn measure(
    config: &DepthPro2Config,
    frames_fd: &OwnedFd,
    frames: u32,
    focal_length_px: Option<f32>,
    single_precision: &[String],
) -> Result<Vec<NodeError>, InferenceServiceError> {
    let started = Instant::now();
    let model = Model::load(&config.model_path).map_err(measurement_failed)?;
    let probes = probes(&model, single_precision).map_err(measurement_failed)?;
    let mut errors = Vec::new();
    let mut remaining = probes.as_slice();
    let mut batches = 0;
    while let Some((first, rest)) = remaining.split_first() {
        let mut bytes = first.bytes;
        let count = 1 + rest
            .iter()
            .take(BATCH_NODES - 1)
            .take_while(|probe| {
                bytes = bytes.saturating_add(probe.bytes);
                bytes <= BATCH_BYTES
            })
            .count();
        let (batch, rest) = remaining.split_at(count);
        let loaded = ProbeBatch::load(config, &model, batch).map_err(measurement_failed)?;
        errors.extend(loaded.measure(batch, frames_fd, frames, focal_length_px)?);
        remaining = rest;
        batches += 1;
    }
    info!(
        provider = %config.execution_provider.as_str(),
        nodes = errors.len(),
        batches,
        frames,
        elapsed = ?started.elapsed(),
        "measured operator precision"
    );
    Ok(errors)
}

fn measurement_failed(error: impl Error) -> InferenceServiceError {
    InferenceServiceError::MeasurementFailed {
        description: describe(&error),
    }
}

fn probes(model: &Model, single_precision: &[String]) -> Result<Vec<Probe>, dp2_graph::GraphError> {
    let (inputs, outputs) = model.interface()?;
    let tensors: HashMap<_, _> = model
        .intermediate_tensors()?
        .into_iter()
        .chain(inputs)
        .chain(outputs)
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect();
    let mut probes = Vec::new();
    for node in model.nodes()? {
        if single_precision.contains(&node.name) || single_precision.contains(&node.operator) {
            continue;
        }
        // Layout and indexing operators only move values that already have
        // the input precision. Keeping them cannot recover discarded bits.
        if matches!(
            node.operator.as_str(),
            "Cast"
                | "Concat"
                | "Constant"
                | "Gather"
                | "Identity"
                | "Reshape"
                | "Slice"
                | "Split"
                | "Squeeze"
                | "Transpose"
        ) {
            continue;
        }
        let outputs: Vec<_> = node
            .outputs
            .into_iter()
            .filter(|name| {
                tensors
                    .get(name)
                    .is_some_and(|tensor| tensor.element_type == "FLOAT")
            })
            .collect();
        let Some(first) = outputs.first() else {
            continue;
        };
        if node.name.is_empty() {
            return Err(dp2_graph::GraphError::UnnamedNode {
                tensor: first.clone(),
            });
        }
        let bytes = node
            .inputs
            .iter()
            .chain(&outputs)
            .filter_map(|name| tensors.get(name))
            .map(tensor_bytes)
            .fold(0, usize::saturating_add);
        probes.push(Probe {
            node: node.name,
            outputs,
            bytes,
        });
    }
    Ok(probes)
}

fn tensor_bytes(tensor: &TensorSummary) -> usize {
    tensor
        .shape
        .iter()
        .try_fold(8_usize, |bytes, size| {
            bytes.checked_mul(usize::try_from((*size)?).ok()?)
        })
        .unwrap_or(BATCH_BYTES)
}

#[derive(Debug, thiserror::Error)]
enum ProbeLoadError {
    #[error(transparent)]
    Graph(#[from] dp2_graph::GraphError),
    #[error(transparent)]
    Depth(#[from] dp2_core::DepthError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

struct ProbeBatch {
    reference: DepthSession,
    target: ActivationProbe,
}

impl ProbeBatch {
    fn load(
        config: &DepthPro2Config,
        model: &Model,
        batch: &[Probe],
    ) -> Result<Self, ProbeLoadError> {
        let outputs: Vec<_> = batch
            .iter()
            .flat_map(|probe| probe.outputs.iter().map(String::as_str))
            .collect();
        let isolated = model.isolating(&outputs)?;
        let (inputs, _) = isolated.interface()?;
        let exposed: BTreeSet<&str> = inputs
            .iter()
            .map(|tensor| tensor.name.as_str())
            .chain(outputs)
            .collect();
        let reference_fd = memfd_with(
            "dp2-probe-reference",
            &model
                .exposing(&exposed.into_iter().collect::<Vec<_>>())?
                .encode(),
        )?;
        let target_fd = memfd_with("dp2-probe-half", &isolated.to_float16(&[])?.encode())?;
        let reference = DepthSession::load(&DepthPro2Config {
            execution_provider: ExecutionProviderPreference::Cpu,
            model_path: fd_path(&reference_fd),
            ..config.clone()
        })?;
        let target = ActivationProbe::load(&DepthPro2Config {
            model_path: fd_path(&target_fd),
            compiled_model_dir: None,
            ..config.clone()
        })?;
        Ok(Self { reference, target })
    }

    fn measure(
        mut self,
        batch: &[Probe],
        frames_fd: &OwnedFd,
        frames: u32,
        focal_length_px: Option<f32>,
    ) -> Result<Vec<NodeError>, InferenceServiceError> {
        let dims = self.reference.graph_spec().input_dimensions;
        let frame_len = 3 * dims.pixel_count();
        let mut pixels = vec![0.0; frame_len * frames as usize];
        slot::read(frames_fd.as_fd(), &mut pixels).map_err(measurement_failed)?;
        let mut errors: Vec<_> = batch
            .iter()
            .flat_map(|probe| probe.outputs.iter().map(|tensor| (tensor.as_str(), 0.0)))
            .collect();
        for frame in pixels.chunks_exact(frame_len) {
            let pixels = ArrayView4::from_shape(
                (1, 3, dims.height() as usize, dims.width() as usize),
                frame,
            )
            .map_err(measurement_failed)?;
            self.reference
                .measure_activations(&pixels, focal_length_px, &mut self.target, &mut errors)
                .map_err(measurement_failed)?;
        }
        let mut errors = errors.into_iter().map(|(_, error)| error);
        Ok(batch
            .iter()
            .map(|probe| {
                let peak = errors
                    .by_ref()
                    .take(probe.outputs.len())
                    .fold(0.0, f64::max);
                NodeError {
                    node: probe.node.clone(),
                    relative_peak: peak.is_finite().then_some(peak),
                }
            })
            .collect())
    }
}
