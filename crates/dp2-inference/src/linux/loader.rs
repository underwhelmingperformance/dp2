// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{path::PathBuf, sync::Arc};

use dp2_core::{DepthError, ErrorCause, SystemClock};
use dp2_depth::{
    DepthPro2Config, EstimatorLoader, ExecutionProviderPreference, LoadedEstimator,
    OnnxDepthPro2Estimator, RestartObserver, TensorSession,
};
use dp2_gpu::LazyGpuContext;
use tracing::warn;

use super::{InferenceError, SupervisedSession};

/// An [`EstimatorLoader`] that loads each model in a child process started
/// from `executable`, which is the daemon's own executable. A
/// [`SupervisedSession`] starts the child again when it fails.
#[derive(Debug, Clone)]
pub struct ChildEstimatorLoader {
    executable: PathBuf,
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
            executable: executable.into(),
        }
    }
}

impl EstimatorLoader for ChildEstimatorLoader {
    fn load(
        &self,
        config: &DepthPro2Config,
        restarts: Arc<dyn RestartObserver>,
    ) -> Result<LoadedEstimator, DepthError> {
        let config = DepthPro2Config {
            gpu_address: config.gpu_address.or_else(|| {
                LazyGpuContext::shared()
                    .get()
                    .and_then(|context| context.pci_address())
            }),
            ..config.clone()
        };
        let session = start_with_fallback(&config, |config| {
            SupervisedSession::start(
                &self.executable,
                config,
                Arc::new(SystemClock::default()),
                Arc::clone(&restarts),
            )
        })
        .map_err(|err| DepthError::LoadFailed {
            path: config.model_path.clone(),
            source: ErrorCause::new(err),
        })?;
        let execution_provider = session.execution_provider();
        Ok(LoadedEstimator {
            estimator: Box::new(OnnxDepthPro2Estimator::with_session(
                session,
                &config.focal_length,
            )),
            execution_provider,
        })
    }
}

/// Starts a session with `start`. Under [`ExecutionProviderPreference::Auto`],
/// a child that fails while it loads the model, as a crashing execution
/// provider makes it do, is started once more with the CPU provider.
fn start_with_fallback<T>(
    config: &DepthPro2Config,
    mut start: impl FnMut(&DepthPro2Config) -> Result<T, InferenceError>,
) -> Result<T, InferenceError> {
    match start(config) {
        Err(err)
            if config.execution_provider == ExecutionProviderPreference::Auto
                && err.is_child_failure() =>
        {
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

#[cfg(test)]
mod tests {
    use dp2_depth::{DepthPro2Config, ExecutionProviderPreference};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{InferenceError, start_with_fallback};
    use crate::InferenceServiceError;

    fn crashed() -> InferenceError {
        InferenceError::Stopped
    }

    fn refused() -> InferenceError {
        InferenceError::Service(InferenceServiceError::LoadFailed {
            description: "no such operator".into(),
        })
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

        let started = start_with_fallback(&config, |config| {
            tried.push(config.execution_provider);
            match first {
                Some(failure) if tried.len() == 1 => Err(failure()),
                _ => Ok(()),
            }
        });

        assert_eq!((tried.as_slice(), started.is_ok()), (attempts, loads));
    }
}
