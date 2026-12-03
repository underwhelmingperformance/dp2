// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{path::Path, sync::Arc};

use dp2_core::{Clock, DepthError, Dimensions, ErrorCause, ExecutionProvider, SourceStop};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, GraphSpec, RawDepth, RestartObserver,
    SharedDepth, SharedTensor, TensorSession,
};
use dp2_graph::PatchGrid;
use ndarray::ArrayView4;
use tracing::{info, warn};

use super::{InferenceError, RemoteSession, remote::ChildSettings};
use crate::{Backoff, ChildMemoryMax, OutcomeRecorder, ProviderFailure};

/// A [`RemoteSession`] that starts its child again when the child or the
/// connection fails. The frame that failed gets an error. Later frames also
/// get errors until [`Backoff`] allows a new child to start.
pub struct SupervisedSession {
    settings: ChildSettings,
    config: DepthPro2Config,
    clock: Arc<dyn Clock>,
    restarts: Arc<dyn RestartObserver>,
    recorder: OutcomeRecorder,
    session: Option<RemoteSession>,
    backoff: Backoff,
    last_failure_was_oom: bool,
    provider_failures: u32,
    /// Whether the session stopped its child on request, so the absence of
    /// a child is not a restart in progress.
    released: bool,
    using_variant: bool,
    spec: GraphSpec,
    execution_provider: ExecutionProvider,
    focal_model_input: Option<Dimensions>,
    /// The grid that the model was exported with, when the child fits the
    /// grid and the model has one.
    exported_grid: Option<PatchGrid>,
}

impl SupervisedSession {
    /// Starts `executable infer` as the child and loads the model that
    /// `config` names, as [`RemoteSession::start`] does. `clock` decides when
    /// a failed child may start again, `restarts` receives each restart, and
    /// `recorder` keeps a provider that keeps failing.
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
    /// use dp2_inference::{OutcomeRecorder, SupervisedSession};
    ///
    /// struct Quiet;
    ///
    /// impl RestartObserver for Quiet {
    ///     fn restarting(&self) {}
    ///     fn restarted(&self, _: dp2_core::ExecutionProvider) {}
    ///     fn closed(&self) {}
    /// }
    ///
    /// let _session = SupervisedSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    ///     Arc::new(SystemClock::default()),
    ///     Arc::new(Quiet),
    ///     OutcomeRecorder::disabled(),
    /// )?;
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn start(
        executable: &Path,
        config: &DepthPro2Config,
        clock: Arc<dyn Clock>,
        restarts: Arc<dyn RestartObserver>,
        recorder: OutcomeRecorder,
    ) -> Result<Self, InferenceError> {
        Self::start_with(
            &ChildSettings::new(executable, ChildMemoryMax::INFERENCE),
            config,
            clock,
            restarts,
            recorder,
        )
    }

    pub(super) fn start_with(
        settings: &ChildSettings,
        config: &DepthPro2Config,
        clock: Arc<dyn Clock>,
        restarts: Arc<dyn RestartObserver>,
        recorder: OutcomeRecorder,
    ) -> Result<Self, InferenceError> {
        let mut config = config.clone();
        let (session, using_variant) = start_remote(settings, &mut config)?;
        Ok(Self {
            settings: settings.clone(),
            config,
            clock,
            restarts,
            recorder,
            spec: session.graph_spec().clone(),
            execution_provider: session.execution_provider(),
            focal_model_input: session.focal_model_input(),
            exported_grid: session.exported_grid(),
            session: Some(session),
            backoff: Backoff::default(),
            last_failure_was_oom: false,
            provider_failures: 0,
            released: false,
            using_variant,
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
    /// use dp2_inference::{OutcomeRecorder, SupervisedSession};
    ///
    /// struct Quiet;
    ///
    /// impl RestartObserver for Quiet {
    ///     fn restarting(&self) {}
    ///     fn restarted(&self, _: dp2_core::ExecutionProvider) {}
    ///     fn closed(&self) {}
    /// }
    ///
    /// let session = SupervisedSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    ///     Arc::new(SystemClock::default()),
    ///     Arc::new(Quiet),
    ///     OutcomeRecorder::disabled(),
    /// )?;
    /// println!("{:?}", session.pid());
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        self.session.as_ref().and_then(RemoteSession::pid)
    }

    pub(super) const fn uses_released_variant(&self) -> bool {
        self.using_variant
    }

    /// The running session, starting a new child first when the previous
    /// one failed and the backoff allows it.
    fn session(&mut self) -> Result<&mut RemoteSession, InferenceError> {
        self.settings.check_shutdown()?;
        if self.session.is_none() {
            if !self.backoff.may_retry(self.clock.now()) {
                return Err(if self.last_failure_was_oom {
                    InferenceError::OutOfMemory
                } else {
                    InferenceError::Restarting
                });
            }
            if std::mem::take(&mut self.released) {
                self.restarts.restarting();
            }
            match start_remote(&self.settings, &mut self.config) {
                Ok((session, using_variant)) => {
                    self.using_variant = using_variant;
                    self.settings.check_shutdown()?;
                    info!("started the inference process again");
                    // A child that loaded the model for another grid reports
                    // another input size.
                    self.spec = session.graph_spec().clone();
                    self.focal_model_input = session.focal_model_input();
                    self.exported_grid = session.exported_grid();
                    self.execution_provider = session.execution_provider();
                    self.restarts.restarted(self.execution_provider);
                    self.session = Some(session);
                }
                Err(err) => {
                    self.settings.check_shutdown()?;
                    warn!(error = %err, "could not restart the inference process");
                    self.failed(&err);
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
        if self.settings.shutdown.is_requested() {
            return Err(InferenceError::Cancelled);
        }
        match &result {
            Err(err) if self.using_variant || !matches!(err, InferenceError::Service(_)) => {
                warn!(error = %err, "the inference process failed");
                self.session = None;
                if self.using_variant {
                    self.config.released_variant = None;
                    self.using_variant = false;
                    self.backoff.failed(self.clock.now());
                } else {
                    self.failed(err);
                }
                self.restarts.restarting();
            }
            _ => {
                self.backoff.succeeded();
                self.provider_failures = 0;
            }
        }
        result
    }
}

impl SupervisedSession {
    /// Records a failure of the child, and moves later children to the CPU
    /// provider when [`cpu_fallback`] says so.
    fn failed(&mut self, error: &InferenceError) {
        self.backoff.failed(self.clock.now());

        self.last_failure_was_oom = matches!(error, InferenceError::OutOfMemory);
        if self.last_failure_was_oom {
            self.provider_failures = 0;
            return;
        }

        self.provider_failures = self.provider_failures.saturating_add(1);
        if let Some(preference) =
            cpu_fallback(self.config.execution_provider, self.provider_failures)
        {
            warn!(
                failures = self.provider_failures,
                "the inference process keeps failing, so later ones use the CPU provider"
            );
            if self.execution_provider != ExecutionProvider::Cpu {
                self.recorder
                    .record(ProviderFailure::Provider(self.execution_provider));
            }
            self.config.execution_provider = preference;
        }
    }
}

fn start_remote(
    settings: &ChildSettings,
    config: &mut DepthPro2Config,
) -> Result<(RemoteSession, bool), InferenceError> {
    start_model(config, &settings.shutdown, |config| {
        RemoteSession::start_with(settings, config)
    })
}

fn start_model<T>(
    config: &mut DepthPro2Config,
    shutdown: &SourceStop,
    mut start: impl FnMut(&DepthPro2Config) -> Result<T, InferenceError>,
) -> Result<(T, bool), InferenceError> {
    if let Some(variant) = config
        .released_variant
        .as_ref()
        .and_then(|variant| variant.configuration(config))
    {
        match start(&variant) {
            Ok(session) => {
                info!(model = %variant.model_path.display(), "loaded the released mixed-precision model");
                return Ok((session, true));
            }
            Err(error) => {
                if shutdown.is_requested() {
                    return Err(InferenceError::Cancelled);
                }
                warn!(%error, "could not load the released mixed-precision model");
                config.released_variant = None;
            }
        }
    }
    start(config).map(|session| (session, false))
}

/// The number of failures in a row after which a child under
/// [`ExecutionProviderPreference::Auto`] falls back to the CPU provider.
const CPU_FALLBACK_AFTER: u32 = 3;

/// The preference for later children after `failures` failures in a row
/// under `preference`, or `None` to keep it. Only `Auto` falls back, because a
/// provider that the user chose explicitly must run the model.
fn cpu_fallback(
    preference: ExecutionProviderPreference,
    failures: u32,
) -> Option<ExecutionProviderPreference> {
    (preference == ExecutionProviderPreference::Auto && failures >= CPU_FALLBACK_AFTER)
        .then_some(ExecutionProviderPreference::Cpu)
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

    /// Asks the current child. Between children, a session on `MIGraphX`
    /// reads shared tensors, as the next child will until an import fails.
    fn reads_shared_tensors(&self) -> bool {
        self.session.as_ref().map_or(
            self.execution_provider == ExecutionProvider::Migraphx,
            RemoteSession::reads_shared_tensors,
        )
    }

    fn infer_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        let result = match self.session() {
            Ok(session) => session.try_infer_shared(pixels, shared, focal_length_px),
            Err(err) => return Err(depth_error(err)),
        };
        self.settle(result).map_err(depth_error)
    }

    /// Starts a new child for a grid of `frames`' shape when that is another
    /// grid than the grid of the frames that the session last fitted.
    fn fit(&mut self, frames: Dimensions) -> Result<(), DepthError> {
        let Some(exported) = self.exported_grid else {
            return Ok(());
        };
        let grid = |frames: Dimensions| exported.fitted(frames.width(), frames.height());
        let previous = self.config.frames.replace(frames);
        if previous.map_or(exported, grid) == grid(frames) {
            return Ok(());
        }
        info!(
            width = frames.width(),
            height = frames.height(),
            "starting the inference process again for a grid of the frames' shape"
        );
        self.session = None;
        self.released = false;
        self.restarts.restarting();
        self.session().map(|_| ()).map_err(depth_error)
    }

    fn writes_shared_tensors(&self) -> bool {
        self.session.as_ref().map_or(
            self.execution_provider == ExecutionProvider::Migraphx,
            RemoteSession::writes_shared_tensors,
        )
    }

    fn infer_to_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        output: SharedTensor<'_>,
        focal_length_px: Option<f32>,
    ) -> Result<SharedDepth, DepthError> {
        let result = match self.session() {
            Ok(session) => session.try_infer_to_shared(pixels, shared, output, focal_length_px),
            Err(err) => return Err(depth_error(err)),
        };
        self.settle(result).map_err(depth_error)
    }

    fn estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, DepthError> {
        let result = self
            .session()
            .map_err(depth_error)?
            .try_estimate_focal_length(pixels);
        if matches!(result, Err(InferenceError::OutOfMemory)) {
            return self.settle(result).map_err(depth_error);
        }
        result.map_err(depth_error)
    }

    fn reset(&mut self) {
        if let Some(session) = &mut self.session {
            session.reset();
        }
    }

    fn release(&mut self) {
        if self.session.take().is_some() {
            info!("stopped the inference process until a frame needs it");
            self.released = true;
        }
    }
}

impl Drop for SupervisedSession {
    fn drop(&mut self) {
        if self.session.is_none() && !self.released {
            self.restarts.closed();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use dp2_core::{Dimensions, SystemClock};
    use dp2_depth::{
        ExecutionProviderPreference, GraphFocal, GraphSpec, ReleasedVariant, RestartObserver,
    };
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{
        ChildSettings, DepthPro2Config, ExecutionProvider, InferenceError, PatchGrid, SourceStop,
        SupervisedSession, cpu_fallback, start_model,
    };
    use crate::{Backoff, ChildMemoryMax, InferenceServiceError, OutcomeRecorder};

    struct Quiet;

    impl RestartObserver for Quiet {
        fn restarting(&self) {}

        fn restarted(&self, _: ExecutionProvider) {}

        fn closed(&self) {}
    }

    fn released_variant() -> ReleasedVariant {
        let grid = PatchGrid {
            rows: 30,
            columns: 40,
        };
        ReleasedVariant {
            path: "half.onnx".into(),
            provider: ExecutionProvider::Migraphx,
            exported_grid: grid,
            validated_grids: vec![grid],
        }
    }

    #[rstest]
    #[case::available(false, &["half.onnx"])]
    #[case::fails_to_load(true, &["half.onnx", "full.onnx"])]
    fn a_released_variant_loads_first_and_the_original_is_the_fallback(
        #[case] fails: bool,
        #[case] attempted: &[&str],
    ) -> Result<(), InferenceError> {
        let mut config = DepthPro2Config {
            released_variant: Some(released_variant()),
            ..DepthPro2Config::new("full.onnx")
        };
        let mut loaded = Vec::new();
        let ((), using_variant) = start_model(&mut config, &SourceStop::new(), |config| {
            loaded.push(config.model_path.clone());
            if fails && config.execution_provider == ExecutionProviderPreference::Migraphx {
                return Err(InferenceError::Restarting);
            }
            Ok(())
        })?;

        assert_eq!(
            (loaded, using_variant, config.released_variant.is_some()),
            (
                attempted
                    .iter()
                    .copied()
                    .map(PathBuf::from)
                    .collect::<Vec<_>>(),
                !fails,
                !fails
            )
        );
        Ok(())
    }

    #[rstest]
    #[case::released(true, 1)]
    #[case::original(false, 0)]
    fn an_inference_error_retries_with_the_original_graph_after_using_a_released_graph(
        #[case] using_variant: bool,
        #[case] restart_failures: u32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut session = SupervisedSession {
            settings: ChildSettings::new("/proc/self/exe", ChildMemoryMax::INFERENCE),
            config: DepthPro2Config {
                released_variant: using_variant.then(released_variant),
                ..DepthPro2Config::new("full.onnx")
            },
            clock: Arc::new(SystemClock::new()),
            restarts: Arc::new(Quiet),
            recorder: OutcomeRecorder::disabled(),
            session: None,
            backoff: Backoff::default(),
            last_failure_was_oom: false,
            provider_failures: 0,
            released: false,
            using_variant,
            spec: GraphSpec {
                input_dimensions: Dimensions::new(560, 420)?,
                focal: GraphFocal::Input,
                state_specs: Vec::new(),
                depth_output_name: "depth".into(),
            },
            execution_provider: ExecutionProvider::Migraphx,
            focal_model_input: None,
            exported_grid: None,
        };

        let result = session.settle::<()>(Err(InferenceError::Service(
            InferenceServiceError::InferFailed {
                description: "inference failed".into(),
            },
        )));
        assert_eq!(
            (
                result.is_err(),
                session.uses_released_variant(),
                session.config.released_variant.is_some(),
                session.backoff.failures(),
            ),
            (true, false, false, restart_failures),
        );
        Ok(())
    }

    #[rstest]
    #[case::two_failures_under_auto(ExecutionProviderPreference::Auto, 2, None)]
    #[case::three_failures_under_auto(
        ExecutionProviderPreference::Auto,
        3,
        Some(ExecutionProviderPreference::Cpu)
    )]
    #[case::a_named_provider(ExecutionProviderPreference::Migraphx, 5, None)]
    #[case::already_on_the_cpu(ExecutionProviderPreference::Cpu, 5, None)]
    fn repeated_failures_under_auto_fall_back_to_the_cpu(
        #[case] preference: ExecutionProviderPreference,
        #[case] failures: u32,
        #[case] fallback: Option<ExecutionProviderPreference>,
    ) {
        assert_eq!(cpu_fallback(preference, failures), fallback);
    }
}
