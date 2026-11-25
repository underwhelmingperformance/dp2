// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
};

use dp2_core::{
    ChangeNotifier, ChangeSubscription, DepthError, DepthEstimator, DownloadPolicy, EstimatorSink,
    JobBoard, JobHandle, JobId, JobKind, JobProgress, JobResult, JobState, ModelControl,
    ModelControlError, ModelDescriptor, ModelId, ModelJob, ModelJobOutcome, ModelRefreshReport,
    ModelRefreshStatus, ModelState, ModelsSnapshot, SettingsStore, UserSettings,
};
use tokio::sync::{Notify, mpsc};
use tracing::{debug, info, warn};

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

/// Why a selection job did not finish with [`JobResult::Done`].
enum JobFailure {
    Canceled(String),
    Failed(String),
}

/// How a job ended.
struct JobOutcome {
    result: JobResult,
    message: Option<String>,
    refresh_results: Vec<ModelRefreshReport>,
}

impl JobOutcome {
    const fn done(refresh_results: Vec<ModelRefreshReport>) -> Self {
        Self {
            result: JobResult::Done,
            message: None,
            refresh_results,
        }
    }

    const fn canceled(reason: String, refresh_results: Vec<ModelRefreshReport>) -> Self {
        Self {
            result: JobResult::Canceled,
            message: Some(reason),
            refresh_results,
        }
    }

    fn from_selection(result: Result<(), JobFailure>) -> Self {
        match result {
            Ok(()) => Self::done(Vec::new()),
            Err(JobFailure::Canceled(reason)) => Self::canceled(reason, Vec::new()),
            Err(JobFailure::Failed(message)) => Self {
                result: JobResult::Failed,
                message: Some(message),
                refresh_results: Vec::new(),
            },
        }
    }
}

/// A request to cancel one job, with the reason given by the first request.
#[derive(Default)]
struct CancelHandle {
    reason: Mutex<Option<String>>,
    notify: Notify,
}

impl CancelHandle {
    fn request(&self, reason: &str) {
        lock(&self.reason).get_or_insert_with(|| reason.to_owned());
        self.notify.notify_waiters();
    }

    fn reason(&self) -> Option<String> {
        lock(&self.reason).clone()
    }

    /// Waits until cancellation is requested and returns the reason.
    async fn requested(&self) -> String {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            // Register for the notification before reading the reason, so a
            // request made between the two still wakes this task.
            notified.as_mut().enable();
            if let Some(reason) = self.reason() {
                return reason;
            }
            notified.await;
        }
    }
}

/// The model installed in the pipeline and the job switching to another
/// model, if there is one.
#[derive(Debug, Default)]
struct Selection {
    installed: Option<ModelId>,
    switching: Option<Switch>,
}

#[derive(Debug, Clone)]
struct Switch {
    model: ModelId,
    job: JobId,
}

/// What the manager knows about one model, kept in memory so listing models
/// does not read the disk.
#[derive(Debug, Clone)]
struct ModelRecord {
    state: ModelState,
    /// Whether a partial download of the model is in the cache.
    partial: bool,
    last_job: Option<ModelJobOutcome>,
}

/// Everything that requests and jobs change, behind one lock so each request
/// sees a consistent state.
struct State {
    board: JobBoard,
    cancels: HashMap<JobId, Arc<CancelHandle>>,
    selection: Selection,
    models: HashMap<ModelId, ModelRecord>,
    downloads: DownloadPolicy,
}

impl State {
    /// Cancels an unfinished job and returns whether there was one. A waiting
    /// job finishes at once. A running job finishes when the task sees the
    /// request.
    fn cancel(&mut self, id: JobId, reason: &str) -> bool {
        if self
            .selection
            .switching
            .as_ref()
            .is_some_and(|switch| switch.job == id)
        {
            self.selection.switching = None;
        }
        match self.board.get(id).map(|job| job.state) {
            Some(JobState::Waiting) => {
                if let Some(job) =
                    self.board
                        .finish(id, JobResult::Canceled, Some(reason.into()), Vec::new())
                {
                    self.record_outcome(&job);
                }
                self.cancels.remove(&id);
                true
            }
            Some(JobState::Running) => {
                if let Some(cancel) = self.cancels.get(&id) {
                    cancel.request(reason);
                }
                true
            }
            Some(JobState::Finished) | None => false,
        }
    }

    fn is_local(&self, id: &ModelId) -> bool {
        self.models
            .get(id)
            .is_some_and(|record| record.state == ModelState::Local)
    }

    /// Whether the downloaded copy or partial download of `id` can be
    /// removed: the model has one, is not installed, has no unfinished job,
    /// and no refresh is running.
    fn can_remove(&self, id: &ModelId) -> bool {
        self.models
            .get(id)
            .is_some_and(|record| record.state == ModelState::Local || record.partial)
            && self.selection.installed.as_ref() != Some(id)
            && self.board.active_job_for(id).is_none()
            && self.board.active_of_kind(JobKind::RefreshModels).is_empty()
    }

    /// Records how a finished selection job ended on its model.
    fn record_outcome(&mut self, job: &ModelJob) {
        let (Some(model), Some(result)) = (&job.model, job.result) else {
            return;
        };
        if let Some(record) = self.models.get_mut(model) {
            record.last_job = Some(ModelJobOutcome {
                job_id: job.id,
                kind: job.kind,
                result,
                refresh: None,
                message: job.message.clone(),
            });
        }
    }

    fn record_mut(&mut self, id: &ModelId) -> Option<&mut ModelRecord> {
        self.models.get_mut(id)
    }
}

struct Inner<S> {
    catalog: ModelCatalog,
    cache: Option<ModelCache<S>>,
    settings: Arc<dyn SettingsStore>,
    loader: Arc<dyn EstimatorLoader>,
    sink: Arc<dyn EstimatorSink>,
    state: Mutex<State>,
    changes: ChangeNotifier,
}

/// The manager's state, locked for a change. Dropping the guard notifies the
/// subscribers of [`ModelControl::subscribe`].
struct Changing<'a> {
    state: MutexGuard<'a, State>,
    changes: &'a ChangeNotifier,
}

impl std::ops::Deref for Changing<'_> {
    type Target = State;

    fn deref(&self) -> &State {
        &self.state
    }
}

impl std::ops::DerefMut for Changing<'_> {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.state
    }
}

impl Drop for Changing<'_> {
    fn drop(&mut self) {
        self.changes.notify();
    }
}

/// Owns the model catalogue and cache and runs model jobs in the background.
///
/// The handle implements [`ModelControl`]: each request returns a
/// [`JobHandle`] at once, and the paired [`ModelManagerTask`] downloads, loads
/// and installs models one job at a time. Clones share the same state.
pub struct ModelManager<S> {
    inner: Arc<Inner<S>>,
    commands: mpsc::UnboundedSender<Command>,
}

impl<S> Clone for ModelManager<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            commands: self.commands.clone(),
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
    /// Unless `downloads` allows downloads, the manager selects only models
    /// with a file on disk and rejects refresh requests, and it can still
    /// remove models from `cache`. Without a `cache`, downloads are
    /// [`DownloadPolicy::Locked`] and the manager cannot remove models.
    /// Changes to the policy are saved to `settings`. Loaded estimators go to
    /// `sink`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     DownloadPolicy, EffectConfig, EffectRegistry, ModelControl, PipelineController, SinkInfo,
    ///     SourceInfo, testing::FakeSettingsStore,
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
    ///     DownloadPolicy::Allowed,
    ///     Arc::new(FakeSettingsStore::new()),
    ///     Arc::new(OnnxEstimatorLoader),
    ///     Arc::new(controller),
    /// );
    /// let snapshot = manager.snapshot();
    /// assert_eq!(
    ///     (snapshot.models.len(), snapshot.downloads),
    ///     (0, DownloadPolicy::Locked)
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(
        catalog: ModelCatalog,
        cache: Option<ModelCache<S>>,
        downloads: DownloadPolicy,
        settings: Arc<dyn SettingsStore>,
        loader: Arc<dyn EstimatorLoader>,
        sink: Arc<dyn EstimatorSink>,
    ) -> (Self, ModelManagerTask<S>) {
        let downloads = if cache.is_some() {
            downloads
        } else {
            DownloadPolicy::Locked
        };
        let models = catalog
            .entries()
            .into_iter()
            .map(|entry| {
                let record = ModelRecord {
                    state: local_state(cache.as_ref(), entry),
                    partial: cache.as_ref().is_some_and(|cache| {
                        entry.downloadable && cache.has_partial(&entry.descriptor.id)
                    }),
                    last_job: None,
                };
                (entry.descriptor.id.clone(), record)
            })
            .collect();
        let (commands_tx, commands_rx) = mpsc::unbounded_channel();
        let inner = Arc::new(Inner {
            catalog,
            cache,
            settings,
            loader,
            sink,
            state: Mutex::new(State {
                board: JobBoard::new(),
                cancels: HashMap::new(),
                selection: Selection::default(),
                models,
                downloads,
            }),
            changes: ChangeNotifier::new(),
        });
        let task = ModelManagerTask {
            inner: Arc::clone(&inner),
            commands: commands_rx,
        };
        (
            Self {
                inner,
                commands: commands_tx,
            },
            task,
        )
    }

    fn queue(
        &self,
        state: &mut State,
        kind: JobKind,
        model: Option<ModelId>,
        command: impl FnOnce(JobId) -> Command,
    ) -> Result<JobHandle, ModelControlError> {
        let handle = state.board.create(kind, model);
        let id = handle.job.id;
        state.cancels.insert(id, Arc::default());
        if self.commands.send(command(id)).is_err() {
            state.board.finish(
                id,
                JobResult::Failed,
                Some(ModelControlError::Stopped.to_string()),
                Vec::new(),
            );
            state.cancels.remove(&id);
            return Err(ModelControlError::Stopped);
        }
        Ok(handle)
    }
}

/// Reads from the disk whether `entry` is local.
fn local_state<S>(cache: Option<&ModelCache<S>>, entry: &ModelEntry) -> ModelState {
    let local = match cache {
        Some(cache) if entry.downloadable => cache.cached_path(&entry.descriptor.id).is_some(),
        _ => entry.config.model_path.is_file(),
    };
    if local {
        ModelState::Local
    } else {
        ModelState::Remote
    }
}

impl<S: ModelSource> ModelControl for ModelManager<S> {
    fn snapshot(&self) -> ModelsSnapshot {
        self.inner.snapshot()
    }

    fn select_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        let entry = self
            .inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        let mut state = self.inner.change();
        if !state.is_local(id) {
            // Another process, such as `dp2 download-model`, may have
            // downloaded the model since the record was made.
            let on_disk = local_state(self.inner.cache.as_ref(), entry);
            if let Some(record) = state.record_mut(id) {
                record.state = on_disk;
            }
        }
        let obtainable =
            state.is_local(id) || (entry.downloadable && state.downloads.allows_downloads());
        if !obtainable {
            return Err(ModelControlError::DownloadDisabled(id.clone()));
        }

        if let Some(switch) = state.selection.switching.clone() {
            if switch.model == *id
                && let Some(existing) = state.board.watch(switch.job)
            {
                debug!(model = %id, job = %switch.job, "a job is already switching to this model");
                return Ok(existing);
            }
            state.cancel(switch.job, "replaced by a newer model selection");
        }

        if state.selection.installed.as_ref() == Some(id) {
            debug!(model = %id, "model is already active");
            return Ok(state
                .board
                .create_done(JobKind::SelectModel, Some(id.clone())));
        }

        let handle = self.queue(&mut state, JobKind::SelectModel, Some(id.clone()), |job| {
            Command::Select {
                job,
                model: id.clone(),
            }
        })?;
        state.selection.switching = Some(Switch {
            model: id.clone(),
            job: handle.job.id,
        });
        info!(model = %id, job = %handle.job.id, "queued model selection");
        Ok(handle)
    }

    fn subscribe(&self) -> ChangeSubscription {
        self.inner.changes.subscribe()
    }

    fn watch_job(&self, id: JobId) -> Result<JobHandle, ModelControlError> {
        lock(&self.inner.state)
            .board
            .watch(id)
            .ok_or(ModelControlError::NoSuchJob(id))
    }

    fn refresh_models(&self) -> Result<JobHandle, ModelControlError> {
        let mut state = self.inner.change();
        if !state.downloads.allows_downloads() {
            return Err(ModelControlError::RefreshDisabled);
        }
        let existing = state
            .board
            .active_of_kind(JobKind::RefreshModels)
            .into_iter()
            .find_map(|job| state.board.watch(job));
        if let Some(existing) = existing {
            debug!(job = %existing.job.id, "a model refresh is already queued");
            return Ok(existing);
        }
        let handle = self.queue(&mut state, JobKind::RefreshModels, None, |job| {
            Command::Refresh { job }
        })?;
        info!(job = %handle.job.id, "queued model refresh");
        Ok(handle)
    }

    fn remove_model(&self, id: &ModelId) -> Result<(), ModelControlError> {
        let entry = self
            .inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        let Some(cache) = self.inner.cache.as_ref().filter(|_| entry.downloadable) else {
            return Err(ModelControlError::NotRemovable(id.clone()));
        };
        let mut state = self.inner.change();
        let held = state
            .models
            .get(id)
            .is_some_and(|record| record.state == ModelState::Local || record.partial);
        if !held {
            return Err(ModelControlError::NotRemovable(id.clone()));
        }
        if !state.can_remove(id) {
            return Err(ModelControlError::ModelInUse(id.clone()));
        }
        cache
            .remove_model(id)
            .map_err(|err| ModelControlError::RemoveFailed {
                id: id.clone(),
                message: err.to_string(),
            })?;
        if let Some(record) = state.record_mut(id) {
            record.state = ModelState::Remote;
            record.partial = false;
            record.last_job = None;
        }
        Ok(())
    }

    fn cancel_job(&self, id: JobId) -> Result<(), ModelControlError> {
        if self.inner.change().cancel(id, "cancelled on request") {
            Ok(())
        } else {
            Err(ModelControlError::NoSuchJob(id))
        }
    }

    fn set_downloads_allowed(&self, allowed: bool) -> Result<(), ModelControlError> {
        let mut state = self.inner.change();
        let next = match (state.downloads, allowed) {
            (DownloadPolicy::Locked, true) => return Err(ModelControlError::DownloadsLocked),
            (DownloadPolicy::Locked, false) => return Ok(()),
            (_, true) => DownloadPolicy::Allowed,
            (_, false) => DownloadPolicy::Off,
        };
        if next == state.downloads {
            return Ok(());
        }
        self.inner
            .settings
            .save(&UserSettings {
                downloads_allowed: allowed,
            })
            .map_err(ModelControlError::SettingsNotSaved)?;
        state.downloads = next;
        if next == DownloadPolicy::Off {
            let downloading: Vec<JobId> = state
                .board
                .jobs()
                .into_iter()
                .filter(|job| match (&job.kind, &job.model) {
                    (JobKind::RefreshModels, _) => true,
                    (JobKind::SelectModel, Some(model)) => !state.is_local(model),
                    (JobKind::SelectModel, None) => false,
                })
                .map(|job| job.id)
                .collect();
            for id in downloading {
                state.cancel(id, "model downloads were turned off");
            }
        }
        info!(policy = ?next, "changed the model download policy");
        Ok(())
    }
}

impl<S: ModelSource> ModelManagerTask<S> {
    /// Runs queued jobs until every [`ModelManager`] handle has been dropped.
    /// Dropping this future stops the running job, and its partial download
    /// stays in the cache for the next attempt to resume.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     DownloadPolicy, EffectConfig, EffectRegistry, PipelineController, SinkInfo, SourceInfo,
    ///     testing::FakeSettingsStore,
    /// };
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
    ///     DownloadPolicy::Locked,
    ///     Arc::new(FakeSettingsStore::new()),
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
    fn change(&self) -> Changing<'_> {
        Changing {
            state: lock(&self.state),
            changes: &self.changes,
        }
    }

    fn snapshot(&self) -> ModelsSnapshot {
        let state = lock(&self.state);
        let models = self
            .catalog
            .entries()
            .into_iter()
            .map(|entry| {
                let id = &entry.descriptor.id;
                let record = state.models.get(id);
                ModelDescriptor {
                    state: record.map_or(ModelState::Remote, |record| record.state),
                    job_id: state.board.active_job_for(id),
                    last_job: record.and_then(|record| record.last_job.clone()),
                    removable: self.cache.is_some() && entry.downloadable && state.can_remove(id),
                    ..entry.descriptor.clone()
                }
            })
            .collect();
        ModelsSnapshot {
            models,
            jobs: state.board.jobs(),
            downloads: state.downloads,
        }
    }

    /// Marks a job as running and returns its cancellation handle, or `None`
    /// if the job was cancelled while it waited.
    fn start(&self, command: &Command) -> Option<Arc<CancelHandle>> {
        let id = command.job();
        let mut state = self.change();
        let cancel = state.cancels.get(&id).cloned()?;
        state.board.start(id)?;
        Some(cancel)
    }

    fn finish(&self, command: &Command, outcome: JobOutcome) {
        let id = command.job();
        let mut state = self.change();
        state.cancels.remove(&id);
        if state
            .selection
            .switching
            .as_ref()
            .is_some_and(|switch| switch.job == id)
        {
            state.selection.switching = None;
        }
        if outcome.result == JobResult::Failed {
            warn!(job = %id, error = ?outcome.message, "model job failed");
        }
        let finished =
            state
                .board
                .finish(id, outcome.result, outcome.message, outcome.refresh_results);
        if let Some(job) = &finished {
            state.record_outcome(job);
            if let Some(model) = &job.model {
                let partial = self
                    .cache
                    .as_ref()
                    .is_some_and(|cache| cache.has_partial(model));
                if let Some(record) = state.record_mut(model) {
                    record.partial = partial;
                }
            }
        }
        drop(state);
        if let Some(job) = finished {
            info!(job = %job.id, result = ?job.result, "model job finished");
        }
    }

    /// Records download progress at most once per percent of the download,
    /// so a large file publishes about a hundred updates.
    fn report_progress(&self, job: JobId, received: u64, total: u64) {
        let step = (total / 100).max(1);
        let mut state = lock(&self.state);
        let previous = state
            .board
            .get(job)
            .and_then(|j| j.progress)
            .map(|p| p.received_bytes);
        let due = match previous {
            None => true,
            Some(previous) => received == total || received >= previous + step,
        };
        if due {
            state.board.set_progress(
                job,
                Some(JobProgress {
                    received_bytes: received,
                    total_bytes: Some(total),
                }),
            );
            drop(state);
            self.changes.notify();
        }
    }

    /// Records that a download for `job` has finished and `model` is local.
    fn downloaded(&self, job: JobId, model: &ModelId) {
        let mut state = self.change();
        state.board.set_progress(job, None);
        if let Some(record) = state.record_mut(model) {
            record.state = ModelState::Local;
        }
    }

    /// Loads a model on a blocking thread. The load cannot be interrupted, so
    /// a job that is cancelled during the load ends after it, and the next
    /// job never loads a model at the same time.
    async fn load(&self, config: DepthPro2Config) -> Result<Box<dyn DepthEstimator>, String> {
        let loader = Arc::clone(&self.loader);
        tokio::task::spawn_blocking(move || loader.load(&config))
            .await
            .map_err(|err| format!("model loader stopped: {err}"))?
            .map_err(|err| err.to_string())
    }
}

impl<S: ModelSource> Inner<S> {
    async fn run(&self, command: Command) {
        let Some(cancel) = self.start(&command) else {
            return;
        };
        let outcome = match &command {
            Command::Select { job, model } => {
                JobOutcome::from_selection(self.select(*job, model, &cancel).await)
            }
            Command::Refresh { job } => self.refresh(*job, &cancel).await,
        };
        self.finish(&command, outcome);
    }

    async fn select(
        &self,
        job: JobId,
        model: &ModelId,
        cancel: &CancelHandle,
    ) -> Result<(), JobFailure> {
        let entry = self
            .catalog
            .get(model)
            .ok_or_else(|| JobFailure::Failed(format!("unknown Depth Pro 2 model '{model}'")))?;
        let mut config = entry.config.clone();
        if let Some(cache) = self.cache.as_ref().filter(|_| entry.downloadable) {
            let progress = |received, total| self.report_progress(job, received, total);
            config.model_path = tokio::select! {
                biased;
                reason = cancel.requested() => return Err(JobFailure::Canceled(reason)),
                path = cache.ensure_model(model, &progress) => {
                    path.map_err(|err| JobFailure::Failed(err.to_string()))?
                }
            };
            self.downloaded(job, model);
        }
        if !config.model_path.is_file() {
            return Err(JobFailure::Failed(format!(
                "model file '{}' does not exist",
                config.model_path.display()
            )));
        }

        let estimator = self.load(config).await.map_err(JobFailure::Failed)?;
        // Install under the state lock, so a request that arrives at the same
        // time sees either the previous model or this one as installed.
        let mut state = self.change();
        if let Some(reason) = cancel.reason() {
            return Err(JobFailure::Canceled(reason));
        }
        self.sink.install_estimator(model.clone(), estimator);
        state.selection.installed = Some(model.clone());
        Ok(())
    }

    async fn refresh(&self, job: JobId, cancel: &CancelHandle) -> JobOutcome {
        let Some(cache) = &self.cache else {
            return JobOutcome::done(Vec::new());
        };
        let mut results = Vec::new();
        for entry in self.catalog.entries() {
            let id = &entry.descriptor.id;
            if !entry.downloadable || !lock(&self.state).is_local(id) {
                continue;
            }
            let progress = |received, total| self.report_progress(job, received, total);
            let refreshed = tokio::select! {
                biased;
                reason = cancel.requested() => return JobOutcome::canceled(reason, results),
                refreshed = cache.refresh_model(id, &progress) => refreshed,
            };
            self.change().board.set_progress(job, None);
            let (status, message) = match refreshed {
                Ok(RefreshOutcome::Updated { path, .. }) => {
                    (ModelRefreshStatus::Updated, self.reload(entry, path).await)
                }
                Ok(RefreshOutcome::UpToDate { .. }) => (ModelRefreshStatus::UpToDate, None),
                Ok(RefreshOutcome::FallbackToCached { warning, .. }) => {
                    (ModelRefreshStatus::FallbackCached, Some(warning))
                }
                Err(err) => (ModelRefreshStatus::Failed, Some(err.to_string())),
            };
            let report = ModelRefreshReport {
                id: id.clone(),
                status,
                message,
            };
            self.record_refresh(job, &report);
            results.push(report);
        }
        JobOutcome::done(results)
    }

    /// Loads the new file of a refreshed model and installs it if the model
    /// is installed, so the pipeline uses the new version. Returns a message
    /// if the new version could not be loaded, in which case the pipeline
    /// keeps the previous version.
    async fn reload(&self, entry: &ModelEntry, path: PathBuf) -> Option<String> {
        let id = &entry.descriptor.id;
        if lock(&self.state).selection.installed.as_ref() != Some(id) {
            return None;
        }
        let mut config = entry.config.clone();
        config.model_path = path;
        match self.load(config).await {
            Ok(estimator) => {
                let state = lock(&self.state);
                if state.selection.installed.as_ref() == Some(id) {
                    self.sink.install_estimator(id.clone(), estimator);
                }
                None
            }
            Err(message) => Some(format!(
                "the new version could not be loaded, so the previous version stays active: {message}"
            )),
        }
    }

    fn record_refresh(&self, job: JobId, report: &ModelRefreshReport) {
        let mut state = self.change();
        let Some(record) = state.record_mut(&report.id) else {
            return;
        };
        if matches!(
            report.status,
            ModelRefreshStatus::Updated | ModelRefreshStatus::UpToDate
        ) {
            record.state = ModelState::Local;
        }
        record.last_job = Some(ModelJobOutcome {
            job_id: job,
            kind: JobKind::RefreshModels,
            result: JobResult::Done,
            refresh: Some(report.status),
            message: report.message.clone(),
        });
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
