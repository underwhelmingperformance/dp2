// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeSet,
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use dp2_core::{DepthError, ErrorCause, SourceStop, VideoFrame};
use dp2_depth::{
    CheckEnvironment, DEFAULT_FOV_DEGREES, DepthPro2Config, ExecutionProviderPreference,
    GraphFocal, TensorSession, VariantCheck, VariantKind, VariantMaker, VariantOutcome,
    VariantSpeed, focal_length_from_fov, frame_to_nchw_f32,
};
use dp2_gpu::LazyGpuContext;
use ndarray::{Array4, ArrayView4};
use serde::Serialize;
use tracing::info;

use super::{
    InferenceError, RemoteSession, VariantWorker, remote::ChildSettings, worker::Calibration,
};
use crate::{ChildMemoryMax, FileVersion};

/// The software that a variant's check depends on. A file that cannot be read
/// counts as absent.
#[derive(Serialize)]
struct Environment {
    onnx_runtime: Option<FileVersion>,
    provider_libraries: Vec<Option<FileVersion>>,
    gpu_address: Option<String>,
    gpu_driver: Option<u32>,
}

/// A [`VariantMaker`] that does every step in `dp2 infer` children started
/// from `executable`. The children run the reference model on the CPU and
/// check candidates on the backend. A [`VariantWorker`](crate::VariantWorker)
/// calibrates the model, measures operators and converts candidates.
#[derive(Debug, Clone)]
pub struct ChildVariantMaker {
    inference: ChildSettings,
    worker: ChildSettings,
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
        let executable = executable.into();
        Self {
            inference: ChildSettings::new(executable.clone(), ChildMemoryMax::INFERENCE),
            worker: ChildSettings::new(executable, ChildMemoryMax::VARIANT_WORKER),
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
    pub fn with_memory_max(self, memory_max: ChildMemoryMax) -> Self {
        self.with_memory_limits(memory_max, memory_max)
    }

    /// Sets separate limits for inference and for calibration and conversion.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::{ChildMemoryMax, ChildVariantMaker};
    ///
    /// let _maker = ChildVariantMaker::new("/proc/self/exe")
    ///     .with_memory_limits(ChildMemoryMax::INFERENCE, "16G".parse()?);
    /// # Ok::<(), dp2_inference::InvalidChildMemoryMax>(())
    /// ```
    #[must_use]
    pub fn with_memory_limits(
        mut self,
        inference_max: ChildMemoryMax,
        worker_max: ChildMemoryMax,
    ) -> Self {
        self.inference.memory_max = inference_max;
        self.worker.memory_max = worker_max;
        self
    }

    /// Cancels child calls and stops the child when the daemon shuts down.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceStop;
    /// use dp2_inference::ChildVariantMaker;
    ///
    /// let _worker = ChildVariantMaker::new("/proc/self/exe").with_shutdown(SourceStop::new());
    /// ```
    #[must_use]
    pub fn with_shutdown(mut self, shutdown: SourceStop) -> Self {
        self.inference.shutdown = shutdown.clone();
        self.worker.shutdown = shutdown;
        self
    }
}

struct ValidationFrames<'a> {
    frames: &'a [ArrayView4<'a, f32>],
    focal_length_px: Option<f32>,
    expected: &'a [f32],
}

/// A candidate that passed the accuracy check, loaded on the backend.
struct Accurate {
    session: RemoteSession,
    check: VariantCheck,
    single_precision: Vec<String>,
}

impl ChildVariantMaker {
    fn check_candidate(
        &self,
        config: &DepthPro2Config,
        output: &Path,
        worker: &mut VariantWorker,
        kept: &[String],
        validation: &ValidationFrames<'_>,
    ) -> Result<(RemoteSession, VariantCheck), DepthError> {
        let file =
            File::create(output).map_err(|err| DepthError::Inference(ErrorCause::new(err)))?;
        worker
            .convert(&config.model_path, file, kept)
            .map_err(inference)?;
        let variant_config = DepthPro2Config {
            model_path: output.to_owned(),
            ..config.clone()
        };
        let mut variant =
            RemoteSession::start_with(&self.inference, &variant_config).map_err(inference)?;
        let actual = depths(&mut variant, validation.frames, validation.focal_length_px)
            .map_err(inference)?;
        let check = VariantCheck::compare(validation.expected, &actual);
        info!(provider = %variant.execution_provider(), single_precision = kept.len(), ?check, "checked model variant accuracy");
        Ok((variant, check))
    }

    /// Checks candidates until one is accurate on the backend, and returns
    /// it, or else the check that the last candidate failed.
    ///
    /// The first candidate leaves the tensors that overflow half precision
    /// to the backend. It has the fewest casts, and it is accurate only on a
    /// backend that computes those tensors in a wider type itself. The
    /// second keeps single-precision nodes around every tensor that
    /// calibration found at risk. The candidates after it also keep the
    /// operators that the backend computes least accurately in half
    /// precision.
    fn accurate_candidate(
        &self,
        config: &DepthPro2Config,
        output: &Path,
        worker: &mut VariantWorker,
        calibration: Calibration,
        validation: &ValidationFrames<'_>,
    ) -> Result<Result<Accurate, VariantCheck>, DepthError> {
        if calibration.single_precision_in_range != calibration.single_precision {
            let single_precision = calibration.single_precision_in_range;
            match self.check_candidate(config, output, worker, &single_precision, validation) {
                Ok((session, check)) if check.passed() => {
                    return Ok(Ok(Accurate {
                        session,
                        check,
                        single_precision,
                    }));
                }
                Ok((_, check)) => info!(
                    ?check,
                    "the backend overflows in half precision, so the next candidate protects \
                     the tensors at risk"
                ),
                Err(error) => info!(
                    %error,
                    "the backend cannot run a variant that leaves overflowing tensors to it"
                ),
            }
        }

        let mut single_precision = calibration.single_precision;
        let (session, mut check) =
            self.check_candidate(config, output, worker, &single_precision, validation)?;
        let provider = session.execution_provider();
        if check.passed() {
            return Ok(Ok(Accurate {
                session,
                check,
                single_precision,
            }));
        }
        drop(session);

        let target = DepthPro2Config {
            execution_provider: provider.into(),
            ..config.clone()
        };
        let errors = worker
            .measure(
                &target,
                validation.frames,
                validation.focal_length_px,
                &single_precision,
            )
            .map_err(inference)?;
        let mut selected: BTreeSet<_> = single_precision.iter().cloned().collect();
        for threshold in [0.004, 0.002, 0.001, 0.0005] {
            let previous = selected.len();
            selected.extend(
                errors
                    .iter()
                    .filter(|error| error.relative_peak.is_none_or(|peak| peak > threshold))
                    .map(|error| error.node.clone()),
            );
            if selected.len() == previous {
                continue;
            }
            single_precision = selected.iter().cloned().collect();
            let (session, retry) =
                self.check_candidate(&target, output, worker, &single_precision, validation)?;
            check = retry;
            info!(
                %provider, threshold,
                single_precision = single_precision.len(),
                ?check, "checked measured model variant accuracy"
            );
            if retry.passed() {
                return Ok(Ok(Accurate {
                    session,
                    check,
                    single_precision,
                }));
            }
        }
        Ok(Err(check))
    }

    fn check_speed(
        &self,
        config: &DepthPro2Config,
        mut variant: RemoteSession,
        check: VariantCheck,
        validation: &ValidationFrames<'_>,
    ) -> Result<(VariantCheck, VariantSpeed), DepthError> {
        let provider = variant.execution_provider();
        let variant_median =
            median_inference_time(&mut variant, validation.frames, validation.focal_length_px)
                .map_err(inference)?;
        drop(variant);

        let original_config = DepthPro2Config {
            execution_provider: provider.into(),
            ..config.clone()
        };
        let mut original =
            RemoteSession::start_with(&self.inference, &original_config).map_err(inference)?;
        for frame in validation.frames {
            original
                .try_infer(frame, validation.focal_length_px)
                .map_err(inference)?;
        }
        let original_median =
            median_inference_time(&mut original, validation.frames, validation.focal_length_px)
                .map_err(inference)?;
        let check = check.requiring_speed(original_median, variant_median);
        info!(%provider, ?original_median, ?variant_median, ?check, "checked model variant speed");
        Ok((
            check,
            VariantSpeed {
                original_median,
                variant_median,
            },
        ))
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
        if frames.is_empty() {
            return Err(inference(InferenceError::NoCalibrationFrames));
        }
        let reference_config = DepthPro2Config {
            execution_provider: ExecutionProviderPreference::Cpu,
            ..config.clone()
        };
        let mut reference =
            RemoteSession::start_with(&self.inference, &reference_config).map_err(inference)?;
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

        let mut worker = VariantWorker::start_with(&self.worker).map_err(inference)?;
        let calibration = worker
            .calibrate(&reference_config, &views, focal_length_px)
            .map_err(inference)?;
        let validation = ValidationFrames {
            frames: &views,
            focal_length_px,
            expected: &expected,
        };
        let accurate =
            match self.accurate_candidate(config, output, &mut worker, calibration, &validation)? {
                Ok(accurate) => accurate,
                Err(check) => return Ok(VariantOutcome::Rejected(check)),
            };
        drop(worker);

        let (check, speed) =
            self.check_speed(config, accurate.session, accurate.check, &validation)?;
        if !check.passed() {
            return Ok(VariantOutcome::Rejected(check));
        }
        Ok(VariantOutcome::Passed {
            single_precision: accurate.single_precision,
            speed,
        })
    }

    fn environment(&self, config: &DepthPro2Config) -> CheckEnvironment {
        let context = LazyGpuContext::shared();
        let gpu = context.get();
        let environment = Environment {
            onnx_runtime: config
                .ort_dylib_path
                .as_deref()
                .and_then(|path| FileVersion::of(path).ok()),
            provider_libraries: config
                .resolved_provider_libraries()
                .iter()
                .map(|path| FileVersion::of(path).ok())
                .collect(),
            gpu_address: config
                .gpu_address
                .or_else(|| gpu?.pci_address())
                .map(|address| address.to_string()),
            gpu_driver: gpu.map(|context| context.driver_version()),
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
        all.extend_from_slice(&session.try_infer(frame, focal_length_px)?.values_meters);
    }
    Ok(all)
}

fn median_inference_time(
    session: &mut RemoteSession,
    frames: &[ArrayView4<'_, f32>],
    focal_length_px: Option<f32>,
) -> Result<Duration, InferenceError> {
    const PASSES: usize = 9;
    for frame in frames {
        session.try_infer(frame, focal_length_px)?;
    }
    let mut times = Vec::with_capacity(frames.len() * PASSES);
    for _ in 0..PASSES {
        for frame in frames {
            let (_, elapsed) = session.timed_infer(frame, focal_length_px)?;
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    let upper = times.len() / 2;
    let lower = times.len().saturating_sub(1) / 2;
    let (Some(&lower), Some(&upper)) = (times.get(lower), times.get(upper)) else {
        return Err(InferenceError::NoCalibrationFrames);
    };
    Ok(lower + upper.saturating_sub(lower) / 2)
}
