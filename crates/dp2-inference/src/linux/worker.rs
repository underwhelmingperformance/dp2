// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Seek, SeekFrom},
    os::fd::{AsFd, OwnedFd},
    path::Path,
};

use dp2_depth::DepthPro2Config;
use ndarray::ArrayView4;
use zlink::{Connection, tokio::unix::Stream};

use super::{
    InferenceError,
    remote::{
        ChildProcess, ChildSettings, ConnectionRuntime, InferenceProxy, load_settings, spawn_child,
    },
    slot,
};
use crate::{ChildMemoryMax, interface::NodeError};

/// The result of [`VariantWorker::calibrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    /// Each float tensor's largest magnitude, which is not a number when a
    /// value was not a number.
    pub magnitudes: BTreeMap<String, f32>,
    /// The nodes that a half-precision variant must keep in single precision.
    pub single_precision: Vec<String>,
    /// The nodes to keep in single precision on a backend that computes the
    /// tensors beyond half precision's range in a wider type itself. The
    /// list equals `single_precision` when no tensor exceeded the range.
    pub single_precision_in_range: Vec<String>,
}

/// A `dp2 infer` child that prepares variants of models, as
/// `docs/model-variants.md` describes. It is not the child that runs the
/// model, so a crash during this work leaves depth running.
pub struct VariantWorker {
    // The connection drops before the runtime that drives it.
    connection: Connection<Stream>,
    runtime: ConnectionRuntime,
    child: ChildProcess,
}

impl VariantWorker {
    /// Starts `executable infer` as the worker.
    ///
    /// # Errors
    ///
    /// Returns an error when the child cannot start.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_inference::VariantWorker;
    ///
    /// let _worker = VariantWorker::start(Path::new("/proc/self/exe"))?;
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn start(executable: &Path) -> Result<Self, InferenceError> {
        Self::start_with(&ChildSettings::new(
            executable,
            ChildMemoryMax::VARIANT_WORKER,
        ))
    }

    pub(super) fn start_with(settings: &ChildSettings) -> Result<Self, InferenceError> {
        let (child, runtime, connection) = spawn_child(settings)?;
        Ok(Self {
            connection,
            runtime,
            child,
        })
    }

    /// Converts the model at `model` to half precision and writes the
    /// converted model to `output` from its start. The nodes in
    /// `single_precision` stay in single precision.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::Service`] when the child cannot convert the
    /// model, and another variant when a file cannot be used or the child
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::{fs::File, path::Path};
    ///
    /// use dp2_inference::VariantWorker;
    ///
    /// let mut worker = VariantWorker::start(Path::new("/proc/self/exe"))?;
    /// let output = File::create("variant.onnx")?;
    /// worker.convert(
    ///     Path::new("model.onnx"),
    ///     output,
    ///     &["node_MatMul_250".to_owned()],
    /// )?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn convert(
        &mut self,
        model: &Path,
        mut output: File,
        single_precision: &[String],
    ) -> Result<(), InferenceError> {
        output.seek(SeekFrom::Start(0))?;
        output.set_len(0)?;
        let fds: Vec<OwnedFd> = vec![File::open(model)?.into(), output.into()];
        let connection = &mut self.connection;
        self.child.reply(
            self.runtime
                .block_on(connection.convert(single_precision, fds)),
        )?;
        Ok(())
    }

    /// Runs the model that `config` describes on the CPU over `frames`, each
    /// a preprocessed 1x3xHxW tensor at the model's input size, with every
    /// float tensor exposed. Returns each tensor's largest magnitude and the
    /// nodes that a half-precision variant must keep in single precision.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::Service`] when the child cannot calibrate
    /// the model, and another variant when the model cannot be opened or the
    /// child fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_depth::DepthPro2Config;
    /// use dp2_inference::VariantWorker;
    /// use ndarray::Array4;
    ///
    /// let mut worker = VariantWorker::start(Path::new("/proc/self/exe"))?;
    /// let frame = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let calibration = worker.calibrate(
    ///     &DepthPro2Config::new("model.onnx"),
    ///     &[frame.view()],
    ///     Some(500.0),
    /// )?;
    /// println!("{:?}", calibration.single_precision);
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn calibrate(
        &mut self,
        config: &DepthPro2Config,
        frames: &[ArrayView4<'_, f32>],
        focal_length_px: Option<f32>,
    ) -> Result<Calibration, InferenceError> {
        let fds = frame_fds(&config.model_path, frames)?;
        let settings = load_settings(config, false);
        // The child reads the number of frames that it is told, so a count
        // that does not fit fails there.
        let count = u32::try_from(frames.len()).unwrap_or(u32::MAX);
        let connection = &mut self.connection;
        let reply = self
            .child
            .reply(self.runtime.block_on(connection.calibrate(
                &settings,
                count,
                focal_length_px,
                fds,
            )))?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the child computed each magnitude in single precision"
        )]
        let magnitudes = reply
            .magnitudes
            .iter()
            .map(|entry| {
                let magnitude = entry.magnitude.map_or(f32::NAN, |value| value as f32);
                (entry.tensor.clone(), magnitude)
            })
            .collect();
        Ok(Calibration {
            magnitudes,
            single_precision: reply.single_precision,
            single_precision_in_range: reply.single_precision_in_range,
        })
    }

    pub(super) fn measure(
        &mut self,
        config: &DepthPro2Config,
        frames: &[ArrayView4<'_, f32>],
        focal_length_px: Option<f32>,
        single_precision: &[String],
    ) -> Result<Vec<NodeError>, InferenceError> {
        let fds = frame_fds(&config.model_path, frames)?;
        let settings = load_settings(config, false);
        let count = u32::try_from(frames.len()).unwrap_or(u32::MAX);
        let connection = &mut self.connection;
        let reply = self.child.reply(self.runtime.block_on(connection.measure(
            &settings,
            count,
            focal_length_px,
            single_precision,
            fds,
        )))?;
        Ok(reply.errors)
    }
}

fn frame_fds(model: &Path, frames: &[ArrayView4<'_, f32>]) -> Result<Vec<OwnedFd>, InferenceError> {
    let values: Vec<f32> = frames
        .iter()
        .flat_map(|frame| frame.iter().copied())
        .collect();
    let frame_slot = slot::create("dp2-calibration-frames", values.len())?;
    slot::write(frame_slot.as_fd(), &values)?;
    Ok(vec![File::open(model)?.into(), frame_slot])
}
