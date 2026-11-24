// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, RwLock},
};

use dp2_core::{
    DepthError, DepthEstimator, EstimatorSink, JobBoard, JobId, JobKind, JobProgress, JobResult,
    JobState, ModelControl, ModelControlError, ModelDescriptor, ModelId, ModelJob, ModelObserver,
    ModelRefreshReport, ModelRefreshStatus, ModelState, ModelsSnapshot,
};
use tokio::sync::{Notify, mpsc};
use tracing::{info, warn};

use crate::{
    DepthPro2Config, ModelCache, ModelCatalog, ModelEntry, ModelSource, OnnxDepthPro2Estimator,
    RefreshOutcome,
};

/// Dependency-injection port for turning a model file into a depth estimator.
pub trait EstimatorLoader: Send + Sync + 'static {
    /// Loads the model described by `config`. This may take seconds, so the
    /// manager calls it on a blocking thread.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError`] if the model cannot be loaded.
    fn load(&self, config: &DepthPro2Config) -> Result<Box<dyn DepthEstimator>, DepthError>;
}

/// [`EstimatorLoader`] that creates ONNX Runtime sessions.
#[derive(Debug, Default, Clone, Copy)]
pub struct OnnxEstimatorLoader;

impl EstimatorLoader for OnnxEstimatorLoader {
    fn load(&self, config: &DepthPro2Config) -> Result<Box<dyn DepthEstimator>, DepthError> {
        Ok(Box::new(OnnxDepthPro2Estimator::from_config(config)?))
    }
}

enum Command {
    Select { job: JobId, model: ModelId },
    Refresh { job: JobId },
}

impl Command {
    const fn job(&self) -> JobId {
        match self {
            Self::Select { job, .. } | Self::Refresh { job } => *job,
        }
    }
}

/// Why a job did not finish with [`JobResult::Done`].
enum JobFailure {
    Canceled(String),
    Failed(String),
}

struct Inner<S> {
    catalog: ModelCatalog,
    cache: Option<ModelCache<S>>,
    loader: Arc<dyn EstimatorLoader>,
    sink: Arc<dyn EstimatorSink>,
    board: Mutex<JobBoard>,
    cancels: Mutex<HashMap<JobId, Arc<Notify>>>,
    observer: RwLock<Option<Arc<dyn ModelObserver>>>,
    commands: mpsc::UnboundedSender<Command>,
}

/// Owns the model catalogue and cache and runs model jobs in the background.
///
/// The handle implements [`ModelControl`]: requests return a queued
/// [`ModelJob`] at once, and the paired [`ModelManagerTask`] downloads, loads
/// and installs models one job at a time. Clones share the same state.
pub struct ModelManager<S> {
    inner: Arc<Inner<S>>,
}

impl<S> Clone for ModelManager<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Runs the jobs queued through a [`ModelManager`]. Spawn
/// [`ModelManagerTask::run`] on a Tokio runtime.
pub struct ModelManagerTask<S> {
    inner: Arc<Inner<S>>,
    commands: mpsc::UnboundedReceiver<Command>,
}

impl<S: ModelSource> ModelManager<S> {
    /// Creates a manager for `catalog`, returning the handle and the task that
    /// runs its jobs.
    ///
    /// When `cache` is `None`, downloads are disabled: the manager selects
    /// only models with a file on disk and rejects refresh requests. Loaded
    /// estimators go to `sink`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     EffectConfig, EffectRegistry, ModelControl, PipelineController, SinkInfo, SourceInfo,
    /// };
    /// use dp2_depth::{HfModelSource, ModelCatalog, ModelManager, OnnxEstimatorLoader};
    ///
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let (manager, _task) = ModelManager::<HfModelSource>::new(
    ///     ModelCatalog::new(),
    ///     None,
    ///     Arc::new(OnnxEstimatorLoader),
    ///     Arc::new(controller),
    /// );
    /// assert!(manager.snapshot().models.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(
        catalog: ModelCatalog,
        cache: Option<ModelCache<S>>,
        loader: Arc<dyn EstimatorLoader>,
        sink: Arc<dyn EstimatorSink>,
    ) -> (Self, ModelManagerTask<S>) {
        let (commands_tx, commands_rx) = mpsc::unbounded_channel();
        let inner = Arc::new(Inner {
            catalog,
            cache,
            loader,
            sink,
            board: Mutex::new(JobBoard::new()),
            cancels: Mutex::new(HashMap::new()),
            observer: RwLock::new(None),
            commands: commands_tx,
        });
        let task = ModelManagerTask {
            inner: Arc::clone(&inner),
            commands: commands_rx,
        };
        (Self { inner }, task)
    }
}

impl<S: ModelSource> ModelControl for ModelManager<S> {
    fn snapshot(&self) -> ModelsSnapshot {
        self.inner.snapshot()
    }

    fn select_model(&self, id: &ModelId) -> Result<ModelJob, ModelControlError> {
        let inner = &self.inner;
        let entry = inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        if inner.state_of(entry) == ModelState::Remote && !inner.can_download(entry) {
            return Err(ModelControlError::DownloadDisabled(id.clone()));
        }

        let superseded = lock(&inner.board).active_of_kind(JobKind::SelectModel);
        for job in superseded {
            inner.cancel(job, "replaced by a newer model selection");
        }
        let job = inner.queue(JobKind::SelectModel, Some(id.clone()), |job| {
            Command::Select {
                job,
                model: id.clone(),
            }
        })?;
        info!(model = %id, job = %job.id, "queued model selection");
        Ok(job)
    }

    fn refresh_models(&self) -> Result<ModelJob, ModelControlError> {
        if self.inner.cache.is_none() {
            return Err(ModelControlError::RefreshDisabled);
        }
        let job = self
            .inner
            .queue(JobKind::RefreshModels, None, |job| Command::Refresh { job })?;
        info!(job = %job.id, "queued model refresh");
        Ok(job)
    }

    fn cancel_job(&self, id: JobId) -> Result<(), ModelControlError> {
        if self.inner.cancel(id, "cancelled on request") {
            Ok(())
        } else {
            Err(ModelControlError::NoSuchJob(id))
        }
    }

    fn set_observer(&self, observer: Arc<dyn ModelObserver>) {
        *self
            .inner
            .observer
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(observer);
    }
}

impl<S: ModelSource> ModelManagerTask<S> {
    /// Runs queued jobs until every [`ModelManager`] handle has been dropped.
    /// Dropping this future cancels the running job and removes its partial
    /// download.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo};
    /// use dp2_depth::{HfModelSource, ModelCatalog, ModelManager, OnnxEstimatorLoader};
    ///
    /// # #[tokio::main]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let controller = PipelineController::new(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SourceInfo {
    ///         name: "in".into(),
    ///         description: "In".into(),
    ///     },
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )?;
    /// let (manager, task) = ModelManager::<HfModelSource>::new(
    ///     ModelCatalog::new(),
    ///     None,
    ///     Arc::new(OnnxEstimatorLoader),
    ///     Arc::new(controller.clone()),
    /// );
    /// let runner = tokio::spawn(task.run());
    /// controller.set_model_control(Arc::new(manager));
    /// runner.abort();
    /// # Ok(())
    /// # }
    /// ```
    pub async fn run(mut self) {
        while let Some(command) = self.commands.recv().await {
            self.inner.run(command).await;
        }
    }

    /// Runs every job queued so far and returns once the queue is empty.
    #[cfg(test)]
    async fn run_pending(&mut self) {
        while let Ok(command) = self.commands.try_recv() {
            self.inner.run(command).await;
        }
    }
}

impl<S> Inner<S> {
    fn can_download(&self, entry: &ModelEntry) -> bool {
        entry.downloadable && self.cache.is_some()
    }

    fn state_of(&self, entry: &ModelEntry) -> ModelState {
        let local = match &self.cache {
            Some(cache) if entry.downloadable => cache.cached_path(&entry.descriptor.id).is_some(),
            _ => entry.config.model_path.is_file(),
        };
        if local {
            ModelState::Local
        } else {
            ModelState::Remote
        }
    }

    fn snapshot(&self) -> ModelsSnapshot {
        let board = lock(&self.board);
        let models = self
            .catalog
            .entries()
            .into_iter()
            .map(|entry| ModelDescriptor {
                state: self.state_of(entry),
                job_id: board.active_job_for(&entry.descriptor.id),
                ..entry.descriptor.clone()
            })
            .collect();
        ModelsSnapshot {
            models,
            jobs: board.jobs(),
        }
    }

    fn notify(&self) {
        let observer = self
            .observer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(observer) = observer {
            observer.on_models_changed(&self.snapshot());
        }
    }

    fn queue(
        &self,
        kind: JobKind,
        model: Option<ModelId>,
        command: impl FnOnce(JobId) -> Command,
    ) -> Result<ModelJob, ModelControlError> {
        let job = lock(&self.board).create(kind, model);
        lock(&self.cancels).insert(job.id, Arc::new(Notify::new()));
        if self.commands.send(command(job.id)).is_err() {
            lock(&self.board).finish(
                job.id,
                JobResult::Failed,
                Some(ModelControlError::Stopped.to_string()),
                Vec::new(),
            );
            lock(&self.cancels).remove(&job.id);
            return Err(ModelControlError::Stopped);
        }
        self.notify();
        Ok(job)
    }

    /// Cancels an unfinished job and returns whether there was one. A waiting
    /// job finishes at once. A running job finishes when the task notices the
    /// cancellation, which drops its download and load.
    fn cancel(&self, id: JobId, reason: &str) -> bool {
        let state = lock(&self.board).get(id).map(|job| job.state);
        match state {
            Some(JobState::Waiting) => {
                lock(&self.board).finish(id, JobResult::Canceled, Some(reason.into()), Vec::new());
                lock(&self.cancels).remove(&id);
                self.notify();
                true
            }
            Some(JobState::Running) => {
                if let Some(cancel) = lock(&self.cancels).get(&id) {
                    cancel.notify_one();
                }
                true
            }
            Some(JobState::Finished) | None => false,
        }
    }

    /// Records download progress, notifying the observer at most once per
    /// percent of the download so that a large file produces about a hundred
    /// updates.
    fn report_progress(&self, job: JobId, received: u64, total: u64) {
        let step = (total / 100).max(1);
        let changed = {
            let mut board = lock(&self.board);
            let previous = board
                .get(job)
                .and_then(|j| j.progress)
                .map(|p| p.received_bytes);
            let due = match previous {
                None => true,
                Some(previous) => received == total || received >= previous + step,
            };
            if due {
                board.set_progress(
                    job,
                    Some(JobProgress {
                        received_bytes: received,
                        total_bytes: Some(total),
                    }),
                );
            }
            due
        };
        if changed {
            self.notify();
        }
    }
}

impl<S: ModelSource> Inner<S> {
    async fn run(&self, command: Command) {
        let id = command.job();
        let cancel = lock(&self.cancels).get(&id).cloned();
        let Some(cancel) = cancel else {
            return;
        };
        if lock(&self.board).start(id).is_none() {
            return;
        }
        self.notify();

        let outcome = tokio::select! {
            biased;
            () = cancel.notified() => Err(JobFailure::Canceled("cancelled on request".into())),
            result = self.execute(&command) => result,
        };
        lock(&self.cancels).remove(&id);

        let finished = match outcome {
            Ok(results) => lock(&self.board).finish(id, JobResult::Done, None, results),
            Err(JobFailure::Canceled(reason)) => {
                lock(&self.board).finish(id, JobResult::Canceled, Some(reason), Vec::new())
            }
            Err(JobFailure::Failed(message)) => {
                warn!(job = %id, error = %message, "model job failed");
                lock(&self.board).finish(id, JobResult::Failed, Some(message), Vec::new())
            }
        };
        if let Some(job) = finished {
            info!(job = %job.id, result = ?job.result, "model job finished");
        }
        self.notify();
    }

    async fn execute(&self, command: &Command) -> Result<Vec<ModelRefreshReport>, JobFailure> {
        match command {
            Command::Select { job, model } => self.select(*job, model).await.map(|()| Vec::new()),
            Command::Refresh { job } => Ok(self.refresh(*job).await),
        }
    }

    async fn select(&self, job: JobId, model: &ModelId) -> Result<(), JobFailure> {
        let entry = self
            .catalog
            .get(model)
            .ok_or_else(|| JobFailure::Failed(format!("unknown Depth Pro 2 model '{model}'")))?;
        let mut config = entry.config.clone();
        if let Some(cache) = self.cache.as_ref().filter(|_| entry.downloadable) {
            let progress = |received, total| self.report_progress(job, received, total);
            config.model_path = cache
                .ensure_model(model, &progress)
                .await
                .map_err(|err| JobFailure::Failed(err.to_string()))?;
            lock(&self.board).set_progress(job, None);
            self.notify();
        }
        if !config.model_path.is_file() {
            return Err(JobFailure::Failed(format!(
                "model file '{}' does not exist",
                config.model_path.display()
            )));
        }

        let loader = Arc::clone(&self.loader);
        let estimator = tokio::task::spawn_blocking(move || loader.load(&config))
            .await
            .map_err(|err| JobFailure::Failed(format!("model loader stopped: {err}")))?
            .map_err(|err| JobFailure::Failed(err.to_string()))?;
        self.sink.install_estimator(model.clone(), estimator);
        Ok(())
    }

    async fn refresh(&self, job: JobId) -> Vec<ModelRefreshReport> {
        let Some(cache) = &self.cache else {
            return Vec::new();
        };
        let mut results = Vec::new();
        for entry in self.catalog.entries() {
            let id = &entry.descriptor.id;
            if !entry.downloadable || cache.cached_path(id).is_none() {
                continue;
            }
            let progress = |received, total| self.report_progress(job, received, total);
            let (status, message) = match cache.refresh_model(id, &progress).await {
                Ok(RefreshOutcome::Updated { .. }) => (ModelRefreshStatus::Updated, None),
                Ok(RefreshOutcome::UpToDate { .. }) => (ModelRefreshStatus::UpToDate, None),
                Ok(RefreshOutcome::FallbackToCached { warning, .. }) => {
                    (ModelRefreshStatus::FallbackCached, Some(warning))
                }
                Err(err) => (ModelRefreshStatus::Failed, Some(err.to_string())),
            };
            lock(&self.board).set_progress(job, None);
            results.push(ModelRefreshReport {
                id: id.clone(),
                status,
                message,
            });
        }
        results
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
