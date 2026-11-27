// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

use dp2_core::{DepthError, ErrorCause, VideoFrame};
use dp2_depth::{
    CheckEnvironment, DEFAULT_FOV_DEGREES, DepthPro2Config, ExecutionProviderPreference,
    GraphFocal, TensorSession, VariantCheck, VariantKind, VariantMaker, VariantOutcome,
    focal_length_from_fov, frame_to_nchw_f32,
};
use dp2_gpu::LazyGpuContext;
use ndarray::{Array4, ArrayView4};
use serde::Serialize;

use super::{InferenceError, RemoteSession, VariantWorker, remote::ChildSettings};
use crate::{ChildMemoryMax, FileVersion};

/// The software that a variant's check depends on. A file that cannot be read
/// counts as absent.
#[derive(Serialize)]
struct Environment {
    onnx_runtime: Option<FileVersion>,
    provider_libraries: Vec<Option<FileVersion>>,
    gpu_driver: Option<u32>,
}

/// A [`VariantMaker`] that does every step in `dp2 infer` children started
/// from `executable`: the model's reference depth on the CPU, calibration and
/// conversion in a [`VariantWorker`](crate::VariantWorker), and the check on
/// the backend.
#[derive(Debug, Clone)]
pub struct ChildVariantMaker {
    settings: ChildSettings,
}

impl ChildVariantMaker {
    /// A maker that starts `executable infer` for each step.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::ChildVariantMaker;
    ///
    /// let _maker = ChildVariantMaker::new("/proc/self/exe");
    /// ```
    #[must_use]
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            settings: ChildSettings::new(executable),
        }
    }

    /// Sets the memory limit for the children that prepare and check variants.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::ChildVariantMaker;
    ///
    /// let _maker = ChildVariantMaker::new("/proc/self/exe").with_memory_max("8G".parse()?);
    /// # Ok::<(), dp2_inference::InvalidChildMemoryMax>(())
    /// ```
    #[must_use]
    pub fn with_memory_max(mut self, memory_max: ChildMemoryMax) -> Self {
        self.settings.memory_max = memory_max;
        self
    }
}

impl VariantMaker for ChildVariantMaker {
    fn make(
        &self,
        config: &DepthPro2Config,
        kind: VariantKind,
        frames: &[Arc<VideoFrame>],
        output: &Path,
    ) -> Result<VariantOutcome, DepthError> {
        match kind {
            VariantKind::HalfPrecision => {}
        }
        let reference_config = DepthPro2Config {
            execution_provider: ExecutionProviderPreference::Cpu,
            ..config.clone()
        };
        let mut reference =
            RemoteSession::start_with(&self.settings, &reference_config).map_err(inference)?;
        let spec = reference.graph_spec().clone();
        let dims = spec.input_dimensions;
        let focal_length_px = match spec.focal {
            GraphFocal::Input => Some(focal_length_from_fov(dims.width(), DEFAULT_FOV_DEGREES)?),
            GraphFocal::Output(_) | GraphFocal::Absent => None,
        };
        let tensors: Vec<Array4<f32>> = frames
            .iter()
            .map(|frame| frame_to_nchw_f32(frame, dims))
            .collect::<Result<_, _>>()
            .map_err(|err| DepthError::Inference(ErrorCause::new(err)))?;
        let views: Vec<ArrayView4<'_, f32>> = tensors.iter().map(|tensor| tensor.view()).collect();
        let expected = depths(&mut reference, &views, focal_length_px).map_err(inference)?;
        drop(reference);

        let mut worker = VariantWorker::start_with(&self.settings).map_err(inference)?;
        let calibration = worker
            .calibrate(&reference_config, &views, focal_length_px)
            .map_err(inference)?;
        let file =
            File::create(output).map_err(|err| DepthError::Inference(ErrorCause::new(err)))?;
        worker
            .convert(&config.model_path, file, &calibration.single_precision)
            .map_err(inference)?;
        drop(worker);

        let variant_config = DepthPro2Config {
            model_path: output.to_owned(),
            ..config.clone()
        };
        let mut variant =
            RemoteSession::start_with(&self.settings, &variant_config).map_err(inference)?;
        let actual = depths(&mut variant, &views, focal_length_px).map_err(inference)?;

        let check = VariantCheck::compare(&expected, &actual);
        if !check.passed() {
            return Ok(VariantOutcome::Rejected(check));
        }
        Ok(VariantOutcome::Passed {
            single_precision: calibration.single_precision,
        })
    }

    fn environment(&self, config: &DepthPro2Config) -> CheckEnvironment {
        let environment = Environment {
            onnx_runtime: config
                .ort_dylib_path
                .as_deref()
                .and_then(|path| FileVersion::of(path).ok()),
            provider_libraries: config
                .provider_library_paths()
                .map(|path| FileVersion::of(path).ok())
                .collect(),
            gpu_driver: LazyGpuContext::shared()
                .get()
                .map(|context| context.driver_version()),
        };
        CheckEnvironment(serde_json::to_string(&environment).unwrap_or_default())
    }
}

fn inference(error: InferenceError) -> DepthError {
    DepthError::Inference(ErrorCause::new(error))
}

/// The depth of every frame, one after another. A streaming model passes its
/// state from each frame to the next.
fn depths(
    session: &mut RemoteSession,
    frames: &[ArrayView4<'_, f32>],
    focal_length_px: Option<f32>,
) -> Result<Vec<f32>, InferenceError> {
    let mut all = Vec::new();
    for frame in frames {
        all.extend(session.try_infer(frame, focal_length_px)?.values_meters);
    }
    Ok(all)
}
