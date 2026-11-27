// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use dp2_core::{Clock, DepthError, Dimensions, ErrorCause, ExecutionProvider};
use dp2_depth::{DepthPro2Config, GraphSpec, RawDepth, RestartObserver, TensorSession};
use ndarray::ArrayView4;
use tracing::{info, warn};

use super::{InferenceError, RemoteSession};
use crate::Backoff;

/// A [`RemoteSession`] that starts its child again when the child or the
/// connection fails. The frame that failed gets an error. Later frames also
/// get errors until [`Backoff`] allows a new child to start.
pub struct SupervisedSession {
    executable: PathBuf,
    config: DepthPro2Config,
    clock: Arc<dyn Clock>,
    restarts: Arc<dyn RestartObserver>,
    session: Option<RemoteSession>,
    backoff: Backoff,
    spec: GraphSpec,
    execution_provider: ExecutionProvider,
    focal_model_input: Option<Dimensions>,
}

impl SupervisedSession {
    /// Starts `executable infer` as the child and loads the model that
    /// `config` names, as [`RemoteSession::start`] does. `clock` decides when
    /// a failed child may start again, and `restarts` receives each restart.
    ///
    /// # Errors
    ///
    /// Returns an error when the first child cannot start or load the model.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_core::SystemClock;
    /// use dp2_depth::{DepthPro2Config, RestartObserver};
    /// use dp2_inference::SupervisedSession;
    ///
    /// struct Quiet;
    ///
    /// impl RestartObserver for Quiet {
    ///     fn restarting(&self) {}
    ///     fn restarted(&self) {}
    ///     fn closed(&self) {}
    /// }
    ///
    /// let _session = SupervisedSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    ///     Arc::new(SystemClock::default()),
    ///     Arc::new(Quiet),
    /// )?;
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn start(
        executable: &Path,
        config: &DepthPro2Config,
        clock: Arc<dyn Clock>,
        restarts: Arc<dyn RestartObserver>,
    ) -> Result<Self, InferenceError> {
        let session = RemoteSession::start(executable, config)?;
        Ok(Self {
            executable: executable.to_owned(),
            config: config.clone(),
            clock,
            restarts,
            spec: session.graph_spec().clone(),
            execution_provider: session.execution_provider(),
            focal_model_input: session.focal_model_input(),
            session: Some(session),
            backoff: Backoff::default(),
        })
    }

    /// The running child's process ID, or `None` while the session waits to
    /// start a new child.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_core::SystemClock;
    /// use dp2_depth::{DepthPro2Config, RestartObserver};
    /// use dp2_inference::SupervisedSession;
    ///
    /// struct Quiet;
    ///
    /// impl RestartObserver for Quiet {
    ///     fn restarting(&self) {}
    ///     fn restarted(&self) {}
    ///     fn closed(&self) {}
    /// }
    ///
    /// let session = SupervisedSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    ///     Arc::new(SystemClock::default()),
    ///     Arc::new(Quiet),
    /// )?;
    /// println!("{:?}", session.pid());
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        self.session.as_ref().and_then(RemoteSession::pid)
    }

    /// The running session, starting a new child first when the previous
    /// one failed and the backoff allows it.
    fn session(&mut self) -> Result<&mut RemoteSession, InferenceError> {
        if self.session.is_none() {
            if !self.backoff.may_retry(self.clock.now()) {
                return Err(InferenceError::Restarting);
            }
            match RemoteSession::start(&self.executable, &self.config) {
                Ok(session) => {
                    info!("started the inference process again");
                    self.session = Some(session);
                    self.restarts.restarted();
                }
                Err(err) => {
                    self.backoff.failed(self.clock.now());
                    return Err(err);
                }
            }
        }
        self.session.as_mut().ok_or(InferenceError::Restarting)
    }

    /// Records the outcome of a call. A child or connection that failed is
    /// dropped, which stops the child, and the backoff decides when a new
    /// one starts.
    fn settle<T>(&mut self, result: Result<T, InferenceError>) -> Result<T, InferenceError> {
        match &result {
            Ok(_) | Err(InferenceError::Service(_)) => self.backoff.succeeded(),
            Err(err) => {
                warn!(error = %err, "the inference process failed");
                self.session = None;
                self.backoff.failed(self.clock.now());
                self.restarts.restarting();
            }
        }
        result
    }
}

fn depth_error(error: InferenceError) -> DepthError {
    DepthError::Inference(ErrorCause::new(error))
}

impl TensorSession for SupervisedSession {
    fn graph_spec(&self) -> &GraphSpec {
        &self.spec
    }

    fn execution_provider(&self) -> ExecutionProvider {
        self.execution_provider
    }

    fn focal_model_input(&self) -> Option<Dimensions> {
        self.focal_model_input
    }

    fn infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        let result = match self.session() {
            Ok(session) => session.try_infer(pixels, focal_length_px),
            Err(err) => return Err(depth_error(err)),
        };
        self.settle(result).map_err(depth_error)
    }

    fn estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, DepthError> {
        self.session()
            .map_err(depth_error)?
            .estimate_focal_length(pixels)
    }

    fn reset(&mut self) {
        if let Some(session) = &mut self.session {
            session.reset();
        }
    }
}

impl Drop for SupervisedSession {
    fn drop(&mut self) {
        if self.session.is_none() {
            self.restarts.closed();
        }
    }
}
