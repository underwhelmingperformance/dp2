// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{path::PathBuf, sync::Arc};

use dp2_core::{DepthError, ErrorCause, SystemClock};
use dp2_depth::{
    DepthPro2Config, EstimatorLoader, LoadedEstimator, OnnxDepthPro2Estimator, RestartObserver,
    TensorSession,
};
use dp2_gpu::LazyGpuContext;

use super::SupervisedSession;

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
        let session = SupervisedSession::start(
            &self.executable,
            &config,
            Arc::new(SystemClock::default()),
            restarts,
        )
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
