// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{io, path::PathBuf, sync::Arc};

use dp2_core::{DepthError, ErrorCause, SourceStop, SystemClock};
use dp2_depth::{
    DepthPro2Config, EstimatorLoader, ExecutionProviderPreference, LoadedEstimator,
    OnnxDepthPro2Estimator, RestartObserver, TensorSession,
};
use dp2_gpu::LazyGpuContext;
use tracing::warn;

use super::{InferenceError, SupervisedSession, remote::ChildSettings};
use crate::{
    ChildMemoryMax, FileVersion, OutcomeKey, OutcomeRecorder, ProviderFailure, ProviderOutcomes,
};

/// An [`EstimatorLoader`] that loads each model in a child process started
/// from `executable`, which is the daemon's own executable. A
/// [`SupervisedSession`] starts the child again when it fails.
#[derive(Clone)]
pub struct ChildEstimatorLoader {
    settings: ChildSettings,
    outcomes: Option<Arc<dyn ProviderOutcomes>>,
}

impl ChildEstimatorLoader {
    /// A loader that starts `executable infer` for each model.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::ChildEstimatorLoader;
    ///
    /// let _loader = ChildEstimatorLoader::new("/proc/self/exe");
    /// ```
    #[must_use]
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            settings: ChildSettings::new(executable, ChildMemoryMax::INFERENCE),
            outcomes: None,
        }
    }

    /// Sets the memory limit for the inference children, including restarts.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::ChildEstimatorLoader;
    ///
    /// let _loader = ChildEstimatorLoader::new("/proc/self/exe").with_memory_max("8G".parse()?);
    /// # Ok::<(), dp2_inference::InvalidChildMemoryMax>(())
    /// ```
    #[must_use]
    pub fn with_memory_max(mut self, memory_max: ChildMemoryMax) -> Self {
        self.settings.memory_max = memory_max;
        self
    }

    /// Cancels child calls and stops the child when the daemon shuts down.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceStop;
    /// use dp2_inference::ChildEstimatorLoader;
    ///
    /// let _worker = ChildEstimatorLoader::new("/proc/self/exe").with_shutdown(SourceStop::new());
    /// ```
    #[must_use]
    pub fn with_shutdown(mut self, shutdown: SourceStop) -> Self {
        self.settings.shutdown = shutdown;
        self
    }

    /// Remembers the failures of execution providers in `outcomes`, and
    /// avoids recorded failures when it loads a model.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn store() -> std::sync::Arc<dyn dp2_inference::ProviderOutcomes> { unimplemented!() }
    /// use dp2_inference::ChildEstimatorLoader;
    ///
    /// let _loader = ChildEstimatorLoader::new("/proc/self/exe").with_outcomes(store());
    /// ```
    #[must_use]
    pub fn with_outcomes(self, outcomes: Arc<dyn ProviderOutcomes>) -> Self {
        Self {
            outcomes: Some(outcomes),
            ..self
        }
    }

    /// The recorder for the model that `config` describes. Without a store,
    /// or when a file of the key cannot be read, it records nothing.
    fn recorder(&self, config: &DepthPro2Config) -> OutcomeRecorder {
        let Some(outcomes) = &self.outcomes else {
            return OutcomeRecorder::disabled();
        };
        match outcome_key(config) {
            Ok(key) => OutcomeRecorder::new(Arc::clone(outcomes), key),
            Err(err) => {
                warn!(error = %err, "cannot identify the model's software, so its failures are not recorded");
                OutcomeRecorder::disabled()
            }
        }
    }
}

/// The key for the failures of the model that `config` describes.
fn outcome_key(config: &DepthPro2Config) -> io::Result<OutcomeKey> {
    Ok(OutcomeKey {
        model: FileVersion::of(&config.model_path)?,
        onnx_runtime: config
            .ort_dylib_path
            .as_deref()
            .map(FileVersion::of)
            .transpose()?,
        provider_libraries: config
            .provider_library_paths()
            .map(FileVersion::of)
            .collect::<io::Result<_>>()?,
        gpu_driver: LazyGpuContext::shared()
            .get()
            .map(|context| context.driver_version()),
    })
}

impl EstimatorLoader for ChildEstimatorLoader {
    fn load(
        &self,
        config: &DepthPro2Config,
        restarts: Arc<dyn RestartObserver>,
    ) -> Result<LoadedEstimator, DepthError> {
        let mut config = DepthPro2Config {
            gpu_address: config.gpu_address.or_else(|| {
                LazyGpuContext::shared()
                    .get()
                    .and_then(|context| context.pci_address())
            }),
            ..config.clone()
        };
        let recorder = self.recorder(&config);
        apply_failures(&mut config, &recorder.failures());
        let session = start_with_fallback(
            &config,
            |config| {
                SupervisedSession::start_with(
                    &self.settings,
                    config,
                    Arc::new(SystemClock::default()),
                    Arc::clone(&restarts),
                    recorder.clone(),
                )
            },
            || recorder.record(ProviderFailure::Load),
        )
        .map_err(|err| DepthError::LoadFailed {
            path: config.model_path.clone(),
            source: ErrorCause::new(err),
        })?;
        let execution_provider = session.execution_provider();
        let used_released_variant = session.uses_released_variant();
        Ok(LoadedEstimator {
            estimator: Box::new(OnnxDepthPro2Estimator::with_session(
                session,
                &config.focal_length,
            )),
            execution_provider,
            used_released_variant,
        })
    }
}

/// Starts a session with `start`. Under [`ExecutionProviderPreference::Auto`],
/// a child that fails while it loads the model, as a crashing execution
/// provider makes it do, is reported to `crashed` and started once more with
/// the CPU provider.
fn start_with_fallback<T>(
    config: &DepthPro2Config,
    mut start: impl FnMut(&DepthPro2Config) -> Result<T, InferenceError>,
    crashed: impl FnOnce(),
) -> Result<T, InferenceError> {
    match start(config) {
        Err(err)
            if config.execution_provider == ExecutionProviderPreference::Auto
                && err.is_child_failure()
                && !matches!(err, InferenceError::OutOfMemory) =>
        {
            crashed();
            warn!(
                error = %err,
                "the inference process failed while it loaded the model, so it loads again on the CPU"
            );
            start(&DepthPro2Config {
                execution_provider: ExecutionProviderPreference::Cpu,
                ..config.clone()
            })
        }
        result => result,
    }
}

/// Changes `config` to avoid the failures that the daemon recorded for its
/// model. Under [`ExecutionProviderPreference::Auto`], a failure while loading
/// moves the model to the CPU provider, and a provider that kept failing is
/// excluded. A provider that the user chose explicitly stays in use.
fn apply_failures(config: &mut DepthPro2Config, failures: &[ProviderFailure]) {
    if config.execution_provider != ExecutionProviderPreference::Auto {
        return;
    }
    for failure in failures {
        match failure {
            ProviderFailure::Load => {
                config.execution_provider = ExecutionProviderPreference::Cpu;
            }
            ProviderFailure::Provider(provider) => config.excluded_providers.push(*provider),
        }
    }
}

#[cfg(test)]
mod tests {
    use dp2_core::ExecutionProvider;
    use dp2_depth::{DepthPro2Config, ExecutionProviderPreference};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{InferenceError, apply_failures, start_with_fallback};
    use crate::{InferenceServiceError, ProviderFailure};

    fn crashed() -> InferenceError {
        InferenceError::Stopped
    }

    fn refused() -> InferenceError {
        InferenceError::Service(InferenceServiceError::LoadFailed {
            description: "no such operator".into(),
        })
    }

    fn out_of_memory() -> InferenceError {
        InferenceError::OutOfMemory
    }

    /// Which providers the loader tries, and whether it ends with a session,
    /// when the first start fails as `first` says.
    #[rstest]
    #[case::auto_loads(ExecutionProviderPreference::Auto, None, &[ExecutionProviderPreference::Auto], true)]
    #[case::auto_crashes(
        ExecutionProviderPreference::Auto,
        Some(crashed as fn() -> InferenceError),
        &[ExecutionProviderPreference::Auto, ExecutionProviderPreference::Cpu],
        true
    )]
    #[case::auto_is_refused(
        ExecutionProviderPreference::Auto,
        Some(refused as fn() -> InferenceError),
        &[ExecutionProviderPreference::Auto],
        false
    )]
    #[case::auto_runs_out_of_memory(
        ExecutionProviderPreference::Auto,
        Some(out_of_memory as fn() -> InferenceError),
        &[ExecutionProviderPreference::Auto],
        false
    )]
    #[case::a_named_provider_crashes(
        ExecutionProviderPreference::Migraphx,
        Some(crashed as fn() -> InferenceError),
        &[ExecutionProviderPreference::Migraphx],
        false
    )]
    fn a_crash_while_loading_under_auto_retries_on_the_cpu(
        #[case] preference: ExecutionProviderPreference,
        #[case] first: Option<fn() -> InferenceError>,
        #[case] attempts: &[ExecutionProviderPreference],
        #[case] loads: bool,
    ) {
        let config = DepthPro2Config {
            execution_provider: preference,
            ..DepthPro2Config::new("model.onnx")
        };
        let mut tried = Vec::new();

        let mut crashes = 0;
        let started = start_with_fallback(
            &config,
            |config| {
                tried.push(config.execution_provider);
                match first {
                    Some(failure) if tried.len() == 1 => Err(failure()),
                    _ => Ok(()),
                }
            },
            || crashes += 1,
        );

        assert_eq!(
            (tried.as_slice(), started.is_ok(), crashes),
            (attempts, loads, attempts.len() - 1)
        );
    }

    /// The preference and exclusions for the next load after `failures`.
    #[rstest]
    #[case::nothing_recorded(ExecutionProviderPreference::Auto, &[], ExecutionProviderPreference::Auto, &[])]
    #[case::a_failed_load(
        ExecutionProviderPreference::Auto,
        &[ProviderFailure::Load],
        ExecutionProviderPreference::Cpu,
        &[]
    )]
    #[case::a_failing_provider(
        ExecutionProviderPreference::Auto,
        &[ProviderFailure::Provider(ExecutionProvider::Migraphx)],
        ExecutionProviderPreference::Auto,
        &[ExecutionProvider::Migraphx]
    )]
    #[case::a_provider_that_the_user_chose(
        ExecutionProviderPreference::Migraphx,
        &[ProviderFailure::Load, ProviderFailure::Provider(ExecutionProvider::Migraphx)],
        ExecutionProviderPreference::Migraphx,
        &[]
    )]
    fn recorded_failures_steer_the_next_load(
        #[case] preference: ExecutionProviderPreference,
        #[case] failures: &[ProviderFailure],
        #[case] next: ExecutionProviderPreference,
        #[case] excluded: &[ExecutionProvider],
    ) {
        let mut config = DepthPro2Config {
            execution_provider: preference,
            ..DepthPro2Config::new("model.onnx")
        };

        apply_failures(&mut config, failures);

        assert_eq!(
            (
                config.execution_provider,
                config.excluded_providers.as_slice()
            ),
            (next, excluded)
        );
    }
}
