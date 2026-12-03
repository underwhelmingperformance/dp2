// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, Weak},
};

use dp2_core::{
    ActiveModel, ChangeNotifier, ChangeSubscription, DepthError, DepthEstimator, Dimensions,
    DownloadPolicy, ErrorCause, EstimatorSink, ExecutionProvider, InputFrames, JobBoard, JobEnd,
    JobHandle, JobId, JobKind, JobPhase, JobProgress, JobStage, JobTarget, ModelControl,
    ModelControlError, ModelDescriptor, ModelId, ModelJob, ModelJobOutcome, ModelOutcome,
    ModelRefreshReport, ModelRefreshStatus, ModelState, ModelsSnapshot, SettingsStore, SourceStop,
    UserSettings,
};
use tokio::sync::{Notify, mpsc};
use tracing::{debug, info, warn};

use crate::{
    CheckEnvironment, DepthPro2Config, ModelCache, ModelCatalog, ModelEntry, ModelOrigin,
    ModelSource, OnnxDepthPro2Estimator, RefreshOutcome, VariantKind, VariantMaker, VariantOutcome,
};

/// Dependency-injection port for turning a model file into a depth estimator.
pub trait EstimatorLoader: Send + Sync + 'static {
    /// Loads the model described by `config`. This may take seconds, so the
    /// manager calls it on a blocking thread. An estimator that runs its model
    /// in another process reports restarts of that process to `restarts`.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError`] if the model cannot be loaded.
    fn load(
        &self,
        config: &DepthPro2Config,
        restarts: Arc<dyn RestartObserver>,
    ) -> Result<LoadedEstimator, DepthError>;
}

/// Receives the restarts of the process that runs a loaded model, so the
/// manager can report each restart as a model job.
pub trait RestartObserver: Send + Sync {
    /// The process failed, and the estimator will start a new one.
    fn restarting(&self);

    /// A new process has loaded the model and runs it on `execution_provider`.
    fn restarted(&self, execution_provider: ExecutionProvider);

    /// The estimator closed while it was restarting, because another model or
    /// another version replaced it.
    fn closed(&self);
}

/// A loaded depth estimator and the execution provider that its session
/// uses.
pub struct LoadedEstimator {
    /// The estimator.
    pub estimator: Box<dyn DepthEstimator>,
    /// The execution provider that runs the estimator's model.
    pub execution_provider: ExecutionProvider,
    /// Whether the loader started the released graph for this model.
    pub used_released_variant: bool,
}

/// [`EstimatorLoader`] that creates ONNX Runtime sessions.
#[derive(Debug, Default, Clone, Copy)]
pub struct OnnxEstimatorLoader;

impl EstimatorLoader for OnnxEstimatorLoader {
    fn load(
        &self,
        config: &DepthPro2Config,
        _restarts: Arc<dyn RestartObserver>,
    ) -> Result<LoadedEstimator, DepthError> {
        let estimator = OnnxDepthPro2Estimator::from_config(config)?;
        Ok(LoadedEstimator {
            execution_provider: estimator.active_execution_provider(),
            estimator: Box::new(estimator),
            used_released_variant: false,
        })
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

/// Which files of a model are on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheFiles {
    /// Neither a complete copy nor a partial download.
    None,
    /// A partial download, which the next download resumes.
    Partial,
    /// A complete copy.
    Complete,
    /// A complete copy and a partial download of a newer version.
    CompleteWithPartial,
}

impl CacheFiles {
    const fn new(complete: bool, partial: bool) -> Self {
        match (complete, partial) {
            (false, false) => Self::None,
            (false, true) => Self::Partial,
            (true, false) => Self::Complete,
            (true, true) => Self::CompleteWithPartial,
        }
    }

    const fn is_complete(self) -> bool {
        matches!(self, Self::Complete | Self::CompleteWithPartial)
    }

    const fn has_partial(self) -> bool {
        matches!(self, Self::Partial | Self::CompleteWithPartial)
    }

    /// Whether there is anything to remove.
    const fn removable(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn state(self) -> ModelState {
        if self.is_complete() {
            ModelState::Local
        } else {
            ModelState::Remote
        }
    }

    const fn with_complete(self, complete: bool) -> Self {
        Self::new(complete, self.has_partial())
    }

    const fn with_partial(self, partial: bool) -> Self {
        Self::new(self.is_complete(), partial)
    }
}

/// Why loading a model on the blocking thread failed.
#[derive(Debug, thiserror::Error)]
enum LoadError {
    /// The blocking thread stopped before it returned the model.
    #[error("the model loader stopped")]
    Stopped(#[from] tokio::task::JoinError),
    /// The loader could not load the model.
    #[error(transparent)]
    Failed(#[from] DepthError),
}

/// What the manager knows about one model, kept in memory so listing models
/// does not read the disk.
#[derive(Debug, Clone)]
struct ModelRecord {
    files: CacheFiles,
    last_job: Option<ModelJobOutcome>,
}

/// Everything that requests and jobs change, behind one lock so each request
/// sees a consistent state.
struct State {
    /// The unfinished jobs, each with the handle that cancels it.
    board: JobBoard<Arc<CancelHandle>>,
    /// The model installed in the pipeline.
    installed: Option<ModelId>,
    /// The model that loads when a frame first needs depth. It is selected
    /// and not installed.
    selected: Option<ModelId>,
    /// The execution provider that runs the installed model.
    installed_provider: Option<ExecutionProvider>,
    /// Whether the pipeline runs the installed model's variant.
    variant_installed: bool,
    /// Whether the installed model's variant could not be made because the
    /// input had no frame to calibrate it on. The manager queues the variant
    /// job again when the input delivers a frame.
    variant_awaits_frame: bool,
    models: HashMap<ModelId, ModelRecord>,
    downloads: DownloadPolicy,
    /// The size of the frame that last needed depth while no model was
    /// loaded. A model loads for frames of this size.
    frames: Option<Dimensions>,
}

impl State {
    /// Cancels an unfinished job and returns whether there was one. A waiting
    /// job finishes at once. A running job finishes when the task sees the
    /// request.
    fn cancel(&mut self, id: JobId, reason: &str) -> bool {
        let Some(job) = self.board.get(id) else {
            return false;
        };
        if job.phase == JobPhase::Waiting {
            let end = JobEnd::Canceled {
                reason: reason.into(),
            };
            if let Some(finished) = self.board.finish(id, end) {
                self.record_outcome(&finished);
            }
        } else if let Some(cancel) = self.board.data(id) {
            cancel.request(reason);
        }
        true
    }

    /// Returns the unfinished selection job that has not been asked to
    /// cancel, with its model. A selection that is cancelled while it loads
    /// stays on the board until the load ends, so the board can have a second
    /// selection job.
    fn switching(&self) -> Option<(JobId, ModelId)> {
        self.board
            .entries()
            .into_iter()
            .find_map(|(job, cancel)| match job.target {
                JobTarget::SelectModel(model) if cancel.reason().is_none() => Some((job.id, model)),
                JobTarget::SelectModel(_)
                | JobTarget::DownloadModel(_)
                | JobTarget::RefreshModels
                | JobTarget::RestartModel(_)
                | JobTarget::MakeVariant(_) => None,
            })
    }

    fn is_local(&self, id: &ModelId) -> bool {
        self.models
            .get(id)
            .is_some_and(|record| record.files.is_complete())
    }

    /// Whether the downloaded copy or partial download of `id` can be
    /// removed: the model has one, is not installed, has no unfinished job,
    /// and no refresh is running.
    fn can_remove(&self, id: &ModelId) -> bool {
        self.models
            .get(id)
            .is_some_and(|record| record.files.removable())
            && self.installed.as_ref() != Some(id)
            && self.selected.as_ref() != Some(id)
            && self.board.active_job_for(id).is_none()
            && self.board.active_of_kind(JobKind::RefreshModels).is_empty()
    }

    /// Records how a finished selection job ended on its model.
    fn record_outcome(&mut self, job: &ModelJob) {
        let JobPhase::Finished(end) = &job.phase else {
            return;
        };
        let (model, outcome) = match &job.target {
            JobTarget::SelectModel(model) => (model, ModelOutcome::Selection(end.clone())),
            JobTarget::DownloadModel(model) => (model, ModelOutcome::Download(end.clone())),
            JobTarget::RefreshModels | JobTarget::RestartModel(_) | JobTarget::MakeVariant(_) => {
                return;
            }
        };
        if let Some(record) = self.models.get_mut(model) {
            record.last_job = Some(ModelJobOutcome {
                job_id: job.id,
                outcome,
            });
        }
    }

    /// Whether the user has no installed, selected or pending model.
    fn is_idle(&self) -> bool {
        self.installed.is_none() && self.selected.is_none() && self.switching().is_none()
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
    variants: Option<VariantSupport>,
    /// Queues jobs that the manager starts itself. A weak sender lets the
    /// task end when every [`ModelManager`] handle has been dropped.
    commands: mpsc::WeakUnboundedSender<JobId>,
    state: Arc<Mutex<State>>,
    changes: ChangeNotifier,
}

/// What the manager needs to make variants of models, as
/// `docs/model-variants.md` describes.
pub struct VariantSupport {
    /// Makes and checks variants.
    pub maker: Arc<dyn VariantMaker>,
    /// The frames from the current input, which variants are calibrated and
    /// checked on.
    pub frames: Arc<dyn InputFrames>,
    /// Whether the manager may convert a model when no cached variant matches.
    pub allow_conversion: bool,
}

/// The [`RestartObserver`] of one loaded model, which reports its restarts as
/// [`JobTarget::RestartModel`] jobs.
struct ModelRestarts {
    model: ModelId,
    state: Arc<Mutex<State>>,
    changes: ChangeNotifier,
    sink: Weak<dyn EstimatorSink>,
}

impl ModelRestarts {
    /// The unfinished restart job of this model.
    fn job(&self, state: &State) -> Option<JobId> {
        let target = JobTarget::RestartModel(self.model.clone());
        state
            .board
            .jobs()
            .into_iter()
            .find(|job| job.target == target)
            .map(|job| job.id)
    }

    /// Finishes this model's restart job, if it has one.
    fn finish(&self, end: JobEnd) {
        let mut state = lock(&self.state);
        let Some(id) = self.job(&state) else {
            return;
        };
        state.board.finish(id, end);
        drop(state);
        self.changes.notify();
    }
}

impl RestartObserver for ModelRestarts {
    fn restarting(&self) {
        let mut state = lock(&self.state);
        if self.job(&state).is_some() {
            return;
        }
        let handle = state
            .board
            .create(JobTarget::RestartModel(self.model.clone()), Arc::default());
        state.board.start(handle.job.id);
        state
            .board
            .set_stage(handle.job.id, Some(JobStage::Preparing));
        drop(state);
        self.changes.notify();
        info!(job = %handle.job.id, model = %self.model, "restarting the inference process");
    }

    fn restarted(&self, execution_provider: ExecutionProvider) {
        {
            let mut state = lock(&self.state);
            if state.installed.as_ref() == Some(&self.model) {
                state.installed_provider = Some(execution_provider);
            }
        }
        if let Some(sink) = self.sink.upgrade() {
            sink.set_execution_provider(&self.model, execution_provider);
        }
        self.finish(JobEnd::Done);
    }

    fn closed(&self) {
        self.finish(JobEnd::Canceled {
            reason: "the model was replaced".into(),
        });
    }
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
    commands: mpsc::UnboundedSender<JobId>,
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
    commands: mpsc::UnboundedReceiver<JobId>,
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
    /// use dp2_core::{DownloadPolicy, ModelControl, testing::FakeSettingsStore};
    /// use dp2_depth::{
    ///     DepthPro2Config, HfModelSource, ModelCatalog, ModelManager, OnnxEstimatorLoader,
    /// };
    ///
    /// let (manager, _task) = ModelManager::<HfModelSource>::new(
    ///     ModelCatalog::new(DepthPro2Config::new("")),
    ///     None,
    ///     DownloadPolicy::Allowed,
    ///     Arc::new(FakeSettingsStore::new()),
    ///     Arc::new(OnnxEstimatorLoader),
    ///     None,
    /// );
    /// let snapshot = manager.snapshot();
    /// assert_eq!(
    ///     (snapshot.models.len(), snapshot.downloads),
    ///     (0, DownloadPolicy::Locked)
    /// );
    /// ```
    #[must_use]
    pub fn new(
        catalog: ModelCatalog,
        cache: Option<ModelCache<S>>,
        downloads: DownloadPolicy,
        settings: Arc<dyn SettingsStore>,
        loader: Arc<dyn EstimatorLoader>,
        variants: Option<VariantSupport>,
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
                    files: model_files(cache.as_ref(), entry),
                    last_job: None,
                };
                (entry.metadata.id.clone(), record)
            })
            .collect();
        let (commands_tx, commands_rx) = mpsc::unbounded_channel();
        let inner = Arc::new(Inner {
            catalog,
            cache,
            settings,
            loader,
            variants,
            commands: commands_tx.downgrade(),
            state: Arc::new(Mutex::new(State {
                board: JobBoard::new(),
                installed: None,
                selected: None,
                installed_provider: None,
                variant_installed: false,
                variant_awaits_frame: false,
                models,
                downloads,
                frames: None,
            })),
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

    fn queue(&self, state: &mut State, target: JobTarget) -> Result<JobHandle, ModelControlError> {
        let handle = state.board.create(target, Arc::default());
        let id = handle.job.id;
        if self.commands.send(id).is_err() {
            let message = ModelControlError::Stopped.to_string();
            state.board.finish(id, JobEnd::Failed { message });
            return Err(ModelControlError::Stopped);
        }
        Ok(handle)
    }
}

/// Reads from the disk which files of `entry` exist.
fn model_files<S>(cache: Option<&ModelCache<S>>, entry: &ModelEntry) -> CacheFiles {
    match (&entry.origin, cache) {
        (ModelOrigin::File(path), _) => CacheFiles::new(path.is_file(), false),
        (ModelOrigin::Hub(spec), Some(cache)) => CacheFiles::new(
            cache.cached_path(&spec.id).is_some(),
            cache.has_partial(&spec.id),
        ),
        (ModelOrigin::Hub(_), None) => CacheFiles::None,
    }
}

impl<S: ModelSource> ModelControl for ModelManager<S> {
    fn snapshot(&self) -> ModelsSnapshot {
        self.inner.snapshot()
    }

    fn select_model_on_demand(&self, id: &ModelId) -> Result<Option<JobHandle>, ModelControlError> {
        let entry = self
            .inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        {
            let mut state = self.inner.change();
            self.inner.read_files(&mut state, entry);
            if state.is_local(id) && state.is_idle() {
                info!(model = %id, "selected a model to load when a frame needs depth");
                state.selected = Some(id.clone());
                return Ok(None);
            }
        }
        self.select_model(id).map(Some)
    }

    fn load_selected(&self, frames: Dimensions) {
        let mut state = lock(&self.inner.state);
        state.frames = Some(frames);
        let Some(id) = state.selected.clone() else {
            return;
        };
        if state.installed.is_some() || state.switching().is_some() {
            return;
        }
        match self.queue(&mut state, JobTarget::SelectModel(id.clone())) {
            Ok(handle) => {
                info!(model = %id, job = %handle.job.id, "a frame needs depth, so the selected model loads");
            }
            Err(err) => warn!(model = %id, error = %err, "could not queue the selected model"),
        }
        drop(state);
        self.inner.changes.notify();
    }

    fn select_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        let entry = self
            .inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        let mut state = self.inner.change();
        self.inner.read_files(&mut state, entry);
        let downloadable = matches!(entry.origin, ModelOrigin::Hub(_));
        let obtainable = state.is_local(id) || (downloadable && state.downloads.allows_downloads());
        if !obtainable {
            return Err(ModelControlError::DownloadDisabled(id.clone()));
        }

        if let Some((job, model)) = state.switching() {
            if model == *id
                && let Some(existing) = state.board.watch(job)
            {
                debug!(model = %id, %job, "a job is already switching to this model");
                return Ok(existing);
            }
            state.cancel(job, "replaced by a newer model selection");
        }

        if state.installed.as_ref() == Some(id) {
            debug!(model = %id, "model is already active");
            // Selecting the active model again is how a user retries a
            // variant that failed, for example because the provider crashed.
            if let Some(provider) = state
                .installed_provider
                .filter(|_| !state.variant_installed)
            {
                self.inner.queue_variant(&mut state, id, provider);
            }
            return Ok(state.board.create_done(JobTarget::SelectModel(id.clone())));
        }

        let handle = self.queue(&mut state, JobTarget::SelectModel(id.clone()))?;
        info!(model = %id, job = %handle.job.id, "queued model selection");
        Ok(handle)
    }

    fn download_model(&self, id: &ModelId) -> Result<JobHandle, ModelControlError> {
        let entry = self
            .inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        if !matches!(entry.origin, ModelOrigin::Hub(_)) {
            return Err(ModelControlError::NotDownloadable(id.clone()));
        }
        let mut state = self.inner.change();
        if !state.is_local(id) {
            let on_disk = model_files(self.inner.cache.as_ref(), entry);
            if let Some(record) = state.record_mut(id) {
                record.files = on_disk;
            }
        }

        if let Some(existing) = state
            .board
            .active_job_for(id)
            .and_then(|job| state.board.watch(job))
        {
            debug!(model = %id, job = %existing.job.id, "a job is already obtaining this model");
            return Ok(existing);
        }
        if state.is_local(id) {
            debug!(model = %id, "model is already downloaded");
            return Ok(state
                .board
                .create_done(JobTarget::DownloadModel(id.clone())));
        }
        if !state.downloads.allows_downloads() {
            return Err(ModelControlError::DownloadDisabled(id.clone()));
        }

        let handle = self.queue(&mut state, JobTarget::DownloadModel(id.clone()))?;
        info!(model = %id, job = %handle.job.id, "queued model download");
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
        let handle = self.queue(&mut state, JobTarget::RefreshModels)?;
        info!(job = %handle.job.id, "queued model refresh");
        Ok(handle)
    }

    fn remove_model(&self, id: &ModelId) -> Result<(), ModelControlError> {
        let entry = self
            .inner
            .catalog
            .get(id)
            .ok_or_else(|| ModelControlError::UnknownModel(id.clone()))?;
        let Some(cache) = self
            .inner
            .cache
            .as_ref()
            .filter(|_| matches!(entry.origin, ModelOrigin::Hub(_)))
        else {
            return Err(ModelControlError::NotRemovable(id.clone()));
        };
        let mut state = self.inner.change();
        let held = state
            .models
            .get(id)
            .is_some_and(|record| record.files.removable());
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
                source: ErrorCause::new(err),
            })?;
        if let Some(record) = state.record_mut(id) {
            record.files = CacheFiles::None;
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
                .filter(|job| match &job.target {
                    JobTarget::RefreshModels => true,
                    JobTarget::SelectModel(model) | JobTarget::DownloadModel(model) => {
                        !state.is_local(model)
                    }
                    JobTarget::RestartModel(_) | JobTarget::MakeVariant(_) => false,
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
    ///     DownloadPolicy, EffectConfig, EffectRegistry, PipelineController, SinkInfo,
    ///     testing::FakeSettingsStore,
    /// };
    /// use dp2_depth::{
    ///     DepthPro2Config, HfModelSource, ModelCatalog, ModelManager, OnnxEstimatorLoader,
    /// };
    ///
    /// # #[tokio::main]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let (manager, task) = ModelManager::<HfModelSource>::new(
    ///     ModelCatalog::new(DepthPro2Config::new("")),
    ///     None,
    ///     DownloadPolicy::Locked,
    ///     Arc::new(FakeSettingsStore::new()),
    ///     Arc::new(OnnxEstimatorLoader),
    ///     None,
    /// );
    /// let controller = PipelineController::builder(
    ///     EffectRegistry::with_builtin_effects(),
    ///     EffectConfig::Passthrough,
    ///     SinkInfo {
    ///         name: "out".into(),
    ///         description: "Out".into(),
    ///     },
    /// )
    /// .models(Arc::new(manager))
    /// .build()?;
    /// let runner = tokio::spawn(task.run(Arc::new(controller)));
    /// runner.abort();
    /// # Ok(())
    /// # }
    /// ```
    pub async fn run(self, sink: Arc<dyn EstimatorSink>) {
        self.run_until_shutdown(sink, SourceStop::new()).await;
    }

    /// Runs model jobs until shutdown, then cancels the queue and waits for
    /// the active job to finish cancelling.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{EstimatorSink, SourceStop};
    /// use dp2_depth::{ModelManagerTask, ModelSource};
    ///
    /// # async fn example<S: ModelSource>(task: ModelManagerTask<S>, sink: Arc<dyn EstimatorSink>) {
    /// let shutdown = SourceStop::new();
    /// shutdown.request();
    /// task.run_until_shutdown(sink, shutdown).await;
    /// # }
    /// ```
    pub async fn run_until_shutdown(mut self, sink: Arc<dyn EstimatorSink>, shutdown: SourceStop) {
        loop {
            let job = tokio::select! {
                biased;
                () = shutdown.requested() => break,
                job = self.commands.recv() => job,
                () = self.inner.frame_for_variant() => {
                    self.inner.queue_waiting_variant();
                    continue;
                }
            };
            let Some(job) = job else {
                return;
            };
            let run = self.inner.run(job, &sink);
            tokio::pin!(run);
            tokio::select! {
                biased;
                () = shutdown.requested() => {
                    self.commands.close();
                    self.inner.cancel_all();
                    run.await;
                    return;
                }
                () = &mut run => {}
            }
        }
        self.commands.close();
        self.inner.cancel_all();
    }

    /// Runs every job queued so far and returns once the queue is empty.
    #[cfg(test)]
    async fn run_pending(&mut self, sink: Arc<dyn EstimatorSink>) {
        while let Ok(job) = self.commands.try_recv() {
            self.inner.run(job, &sink).await;
        }
    }
}

impl<S> Inner<S> {
    /// Reads from disk whether `entry`'s files are local, unless the record
    /// already says so. Another process, such as `dp2 download-model`, may
    /// have downloaded the model since the record was made.
    fn read_files(&self, state: &mut State, entry: &ModelEntry) {
        let id = &entry.metadata.id;
        if state.is_local(id) {
            return;
        }
        let on_disk = model_files(self.cache.as_ref(), entry);
        if let Some(record) = state.record_mut(id) {
            record.files = on_disk;
        }
    }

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
                let metadata = &entry.metadata;
                let id = &metadata.id;
                let record = state.models.get(id);
                ModelDescriptor {
                    id: id.clone(),
                    name: metadata.name.clone(),
                    description: metadata.description.clone(),
                    size_label: metadata.size_label.clone(),
                    tier: metadata.tier,
                    streaming: metadata.streaming,
                    state: record.map_or(ModelState::Remote, |record| record.files.state()),
                    job_id: state.board.active_job_for(id),
                    last_job: record.and_then(|record| record.last_job.clone()),
                    removable: self.cache.is_some()
                        && matches!(entry.origin, ModelOrigin::Hub(_))
                        && state.can_remove(id),
                }
            })
            .collect();
        ModelsSnapshot {
            models,
            jobs: state.board.jobs(),
            downloads: state.downloads,
        }
    }

    fn cancel_all(&self) {
        let mut state = self.change();
        for job in state.board.jobs() {
            state.cancel(job.id, "the daemon is shutting down");
        }
    }

    /// Starts the job `id` and returns its target and cancellation handle,
    /// or `None` if the job was cancelled while it waited.
    fn start(&self, id: JobId) -> Option<(JobTarget, Arc<CancelHandle>)> {
        let mut state = self.change();
        let cancel = Arc::clone(state.board.data(id)?);
        let job = state.board.start(id)?;
        Some((job.target, cancel))
    }

    fn finish(&self, id: JobId, end: JobEnd) {
        let mut state = self.change();
        if let JobEnd::Failed { message } = &end {
            warn!(job = %id, error = %message, "model job failed");
        }
        let Some(job) = state.board.finish(id, end) else {
            return;
        };
        state.record_outcome(&job);
        if let Some(model) = job.target.model() {
            let partial = self
                .cache
                .as_ref()
                .is_some_and(|cache| cache.has_partial(model));
            if let Some(record) = state.record_mut(model) {
                record.files = record.files.with_partial(partial);
            }
        }
        drop(state);
        let result = job.phase.end().map(JobEnd::result);
        info!(job = %job.id, ?result, "model job finished");
    }

    /// Records download progress at most once per percent of the download,
    /// so a large file publishes about a hundred updates.
    fn report_progress(&self, job: JobId, received: u64, total: u64) {
        let step = (total / 100).max(1);
        let mut state = lock(&self.state);
        let previous = state
            .board
            .get(job)
            .and_then(|j| j.phase.progress())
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
            record.files = record.files.with_complete(true);
        }
    }

    /// Loads a model on a blocking thread. The load cannot be interrupted, so
    /// a job that is cancelled during the load ends after it, and the next
    /// job never loads a model at the same time.
    async fn load(
        &self,
        model: &ModelId,
        config: DepthPro2Config,
        sink: &Arc<dyn EstimatorSink>,
    ) -> Result<LoadedEstimator, LoadError> {
        let loader = Arc::clone(&self.loader);
        let config = DepthPro2Config {
            frames: lock(&self.state).frames,
            ..config
        };
        let restarts = Arc::new(ModelRestarts {
            model: model.clone(),
            state: Arc::clone(&self.state),
            changes: self.changes.clone(),
            sink: Arc::downgrade(sink),
        });
        Ok(tokio::task::spawn_blocking(move || loader.load(&config, restarts)).await??)
    }
}

impl<S: ModelSource> Inner<S> {
    async fn run(&self, id: JobId, sink: &Arc<dyn EstimatorSink>) {
        let Some((target, cancel)) = self.start(id) else {
            return;
        };
        let end = match &target {
            JobTarget::SelectModel(model) => match self.select(id, model, &cancel, sink).await {
                Ok(()) => JobEnd::Done,
                Err(end) => end,
            },
            JobTarget::DownloadModel(model) => {
                match self.download(id, model, &cancel, sink).await {
                    Ok(()) => JobEnd::Done,
                    Err(end) => end,
                }
            }
            JobTarget::RefreshModels => self.refresh(id, &cancel, sink).await,
            // A restart job starts running when the manager creates it, so it
            // never reaches the queue.
            JobTarget::RestartModel(_) => return,
            JobTarget::MakeVariant(model) => self.make_variant(id, model, &cancel, sink).await,
        };
        let end = cancel
            .reason()
            .map_or(end, |reason| JobEnd::Canceled { reason });
        if let JobTarget::SelectModel(model) = &target
            && end != JobEnd::Done
        {
            self.withdraw_selection(model, sink);
        }
        self.finish(id, end);
    }

    /// Forgets that `model` loads on demand, after its load did not finish.
    /// The pipeline asks for the selected model with every frame that needs
    /// depth, so a selection that stayed would start the load again at once.
    fn withdraw_selection(&self, model: &ModelId, sink: &Arc<dyn EstimatorSink>) {
        let mut state = self.change();
        if state.selected.as_ref() != Some(model) {
            return;
        }
        state.selected = None;
        sink.set_selected_model(None);
    }

    /// Downloads, loads and installs `model`. Returns how the job ended if it
    /// did not finish.
    async fn select(
        &self,
        job: JobId,
        model: &ModelId,
        cancel: &CancelHandle,
        sink: &Arc<dyn EstimatorSink>,
    ) -> Result<(), JobEnd> {
        let path = self.obtain(job, model, cancel).await?;
        self.change()
            .board
            .set_stage(job, Some(JobStage::Preparing));
        self.install(model, path, cancel, sink).await
    }

    /// Downloads `model` and selects it for loading on demand when the user
    /// has no other selection.
    async fn download(
        &self,
        job: JobId,
        model: &ModelId,
        cancel: &CancelHandle,
        sink: &Arc<dyn EstimatorSink>,
    ) -> Result<(), JobEnd> {
        self.obtain(job, model, cancel).await?;
        let mut state = self.change();
        if let Some(reason) = cancel.reason() {
            return Err(JobEnd::Canceled { reason });
        }
        if state.is_idle() {
            state.selected = Some(model.clone());
            sink.set_selected_model(Some(model.clone()));
        }
        Ok(())
    }

    /// Returns the path of `model`'s file, downloading it first if the model
    /// comes from the Hub.
    async fn obtain(
        &self,
        job: JobId,
        model: &ModelId,
        cancel: &CancelHandle,
    ) -> Result<PathBuf, JobEnd> {
        let entry = self.catalog.get(model).ok_or_else(|| JobEnd::Failed {
            message: format!("unknown Depth Pro 2 model '{model}'"),
        })?;
        match &entry.origin {
            ModelOrigin::File(path) => Ok(path.clone()),
            ModelOrigin::Hub(_) => {
                let cache = self.cache.as_ref().ok_or_else(|| JobEnd::Failed {
                    message: format!("no model cache is configured to download '{model}'"),
                })?;
                {
                    let mut state = self.change();
                    if !state.is_local(model) {
                        state
                            .board
                            .set_stage(job, Some(JobStage::Downloading(None)));
                    }
                }
                let progress = |received, total| self.report_progress(job, received, total);
                let path = tokio::select! {
                    biased;
                    reason = cancel.requested() => return Err(JobEnd::Canceled { reason }),
                    path = cache.ensure_model(model, &progress) => {
                        path.map_err(|err| JobEnd::Failed { message: err.to_string() })?
                    }
                };
                self.downloaded(job, model);
                Ok(path)
            }
        }
    }

    /// Loads the model at `path` and installs it as `model`.
    async fn install(
        &self,
        model: &ModelId,
        path: PathBuf,
        cancel: &CancelHandle,
        sink: &Arc<dyn EstimatorSink>,
    ) -> Result<(), JobEnd> {
        let mut config = self.catalog.config_for(path);
        config.released_variant = self
            .cache
            .as_ref()
            .and_then(|cache| self.catalog.released_variant(model, cache));
        if !config.model_path.is_file() {
            return Err(JobEnd::Failed {
                message: format!(
                    "model file '{}' does not exist",
                    config.model_path.display()
                ),
            });
        }

        let loaded = self
            .load(model, config, sink)
            .await
            .map_err(|err| JobEnd::Failed {
                message: err.to_string(),
            })?;
        // Install under the state lock, so a request that arrives at the same
        // time sees either the previous model or this one as installed.
        let mut state = self.change();
        if let Some(reason) = cancel.reason() {
            return Err(JobEnd::Canceled { reason });
        }
        let provider = loaded.execution_provider;
        sink.install_estimator(
            ActiveModel {
                id: model.clone(),
                execution_provider: Some(provider),
            },
            loaded.estimator,
        );
        state.installed = Some(model.clone());
        state.selected = None;
        state.installed_provider = Some(provider);
        state.variant_installed = false;
        if !loaded.used_released_variant {
            self.queue_variant(&mut state, model, provider);
        }
        Ok(())
    }

    /// Waits until the input has a frame, when a variant is waiting for one.
    /// While no variant is waiting, this never returns.
    async fn frame_for_variant(&self) {
        let waiting = lock(&self.state).variant_awaits_frame;
        let Some(support) = self.variants.as_ref().filter(|_| waiting) else {
            return std::future::pending().await;
        };
        loop {
            // Subscribing before the check means that a frame which arrives
            // between the check and the wait still wakes the task.
            let mut changes = support.frames.input_changes();
            if support.frames.latest_input().is_some() {
                return;
            }
            changes.changed().await;
        }
    }

    /// Queues the variant job for the installed model again, if its variant
    /// was waiting for an input frame.
    fn queue_waiting_variant(&self) {
        let mut state = self.change();
        if !state.variant_awaits_frame {
            return;
        }
        if let (Some(model), Some(provider)) = (state.installed.clone(), state.installed_provider) {
            self.queue_variant(&mut state, &model, provider);
        }
    }

    /// Queues a [`JobTarget::MakeVariant`] job for `model` when its provider
    /// uses a kind of variant, the manager can make variants and store them,
    /// and no such job is queued already.
    fn queue_variant(&self, state: &mut State, model: &ModelId, provider: ExecutionProvider) {
        state.variant_awaits_frame = false;
        let (Some(support), Some(cache), Some(kind)) = (
            &self.variants,
            &self.cache,
            VariantKind::for_provider(provider),
        ) else {
            return;
        };
        if !support.allow_conversion && !cache.has_variant_for(model, kind, provider) {
            return;
        }
        let target = JobTarget::MakeVariant(model.clone());
        if state.board.jobs().iter().any(|job| job.target == target) {
            return;
        }
        let Some(commands) = self.commands.upgrade() else {
            return;
        };
        let handle = state.board.create(target, Arc::default());
        if commands.send(handle.job.id).is_err() {
            state.board.finish(
                handle.job.id,
                JobEnd::Failed {
                    message: "the model manager has stopped".into(),
                },
            );
        }
    }

    /// Switches the installed `model` to its variant for the installed
    /// provider, making the variant first when the cache has none that passed
    /// on that provider.
    async fn make_variant(
        &self,
        job: JobId,
        model: &ModelId,
        cancel: &CancelHandle,
        sink: &Arc<dyn EstimatorSink>,
    ) -> JobEnd {
        let (Some(support), Some(cache)) = (&self.variants, &self.cache) else {
            return JobEnd::Done;
        };
        let replaced = || JobEnd::Canceled {
            reason: "another model replaced it".into(),
        };
        let provider = {
            let state = lock(&self.state);
            if state.installed.as_ref() != Some(model) {
                return replaced();
            }
            state.installed_provider
        };
        let Some((provider, kind)) =
            provider.and_then(|provider| Some((provider, VariantKind::for_provider(provider)?)))
        else {
            return JobEnd::Done;
        };
        let Some(source) = cache.cached_path(model) else {
            return JobEnd::Failed {
                message: format!("model '{model}' has no file in the cache"),
            };
        };
        let environment = support.maker.environment(&self.catalog.config_for(source));
        let path = if let Some(path) = cache.variant(model, kind, provider, &environment) {
            path
        } else {
            if !support.allow_conversion {
                return JobEnd::Done;
            }
            if let Some(check) = cache.variant_rejection(model, kind, provider, &environment) {
                debug!(%model, %provider, ?check, "the backend already rejected the variant");
                return JobEnd::Done;
            }
            self.change()
                .board
                .set_stage(job, Some(JobStage::Optimising));
            match self
                .build_variant(model, kind, provider, &environment, cancel)
                .await
            {
                Ok(path) => path,
                Err(end) => return end,
            }
        };

        let variant_config = DepthPro2Config {
            execution_provider: provider.into(),
            ..self.catalog.config_for(path)
        };
        self.change()
            .board
            .set_stage(job, Some(JobStage::Optimising));
        let loaded = match self.load(model, variant_config, sink).await {
            Ok(loaded) => loaded,
            Err(err) => {
                return JobEnd::Failed {
                    message: err.to_string(),
                };
            }
        };
        let mut state = self.change();
        if let Some(reason) = cancel.reason() {
            return JobEnd::Canceled { reason };
        }
        if state.installed.as_ref() != Some(model) {
            return replaced();
        }
        sink.install_estimator(
            ActiveModel {
                id: model.clone(),
                execution_provider: Some(loaded.execution_provider),
            },
            loaded.estimator,
        );
        state.installed_provider = Some(loaded.execution_provider);
        state.variant_installed = true;
        JobEnd::Done
    }

    /// Makes `model`'s variant of `kind` from the latest input frame, checks
    /// it on `provider`, and installs it in the cache if it passes.
    async fn build_variant(
        &self,
        model: &ModelId,
        kind: VariantKind,
        provider: ExecutionProvider,
        environment: &CheckEnvironment,
        cancel: &CancelHandle,
    ) -> Result<PathBuf, JobEnd> {
        let (Some(support), Some(cache)) = (&self.variants, &self.cache) else {
            return Err(JobEnd::Done);
        };
        let failed = |message: String| JobEnd::Failed { message };
        let Some(frame) = support.frames.latest_input() else {
            debug!(%model, "making the variant when the input delivers a frame to calibrate it on");
            lock(&self.state).variant_awaits_frame = true;
            return Err(JobEnd::Done);
        };
        let source = cache
            .cached_path(model)
            .ok_or_else(|| failed(format!("model '{model}' has no file in the cache")))?;
        let staging = cache
            .variant_staging_path(model, kind)
            .ok_or_else(|| failed(format!("the cache does not know model '{model}'")))?;
        let config = DepthPro2Config {
            execution_provider: provider.into(),
            ..self.catalog.config_for(source)
        };
        let maker = Arc::clone(&support.maker);
        let output = staging.clone();
        let outcome =
            tokio::task::spawn_blocking(move || maker.make(&config, kind, &[frame], &output)).await;
        let failure = match outcome {
            _ if let Some(reason) = cancel.reason() => JobEnd::Canceled { reason },
            Ok(Ok(VariantOutcome::Passed {
                single_precision,
                speed,
            })) => {
                info!(
                    %provider,
                    original_median = ?speed.original_median,
                    variant_median = ?speed.variant_median,
                    "model variant passed its checks"
                );
                return cache
                    .install_variant(model, kind, &single_precision, provider, environment)
                    .map_err(|err| failed(err.to_string()));
            }
            Ok(Ok(VariantOutcome::Rejected(check))) => {
                match cache.reject_variant(model, kind, provider, environment, check) {
                    Ok(()) => failed(format!(
                        "the variant failed its check on {provider}: {check:?}"
                    )),
                    Err(err) => failed(err.to_string()),
                }
            }
            Ok(Err(err)) => failed(err.to_string()),
            Err(err) => failed(err.to_string()),
        };
        if let Err(err) = std::fs::remove_file(&staging)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            debug!(error = %err, "could not remove the incomplete variant");
        }
        Err(failure)
    }

    async fn refresh(
        &self,
        job: JobId,
        cancel: &CancelHandle,
        sink: &Arc<dyn EstimatorSink>,
    ) -> JobEnd {
        let Some(cache) = &self.cache else {
            return JobEnd::Done;
        };
        for entry in self.catalog.entries() {
            let id = &entry.metadata.id;
            if !matches!(entry.origin, ModelOrigin::Hub(_)) || !lock(&self.state).is_local(id) {
                continue;
            }
            let progress = |received, total| self.report_progress(job, received, total);
            let refreshed = tokio::select! {
                biased;
                reason = cancel.requested() => return JobEnd::Canceled { reason },
                refreshed = cache.refresh_model(id, &progress) => refreshed,
            };
            self.change().board.set_progress(job, None);
            let (status, message) = match refreshed {
                Ok(RefreshOutcome::Updated { path, .. }) => (
                    ModelRefreshStatus::Updated,
                    self.reload(job, entry, path, sink).await,
                ),
                Ok(RefreshOutcome::UpToDate { .. }) => (ModelRefreshStatus::UpToDate, None),
                Ok(RefreshOutcome::FallbackToCached { warning, .. }) => {
                    (ModelRefreshStatus::FallbackCached, Some(warning))
                }
                Err(err) => (ModelRefreshStatus::Failed, Some(err.to_string())),
            };
            self.record_refresh(
                job,
                ModelRefreshReport {
                    id: id.clone(),
                    status,
                    message,
                },
            );
        }
        JobEnd::Done
    }

    /// Loads the new file of a refreshed model and installs it if the model
    /// is installed, so the pipeline uses the new version. Returns a message
    /// if the new version could not be loaded, in which case the pipeline
    /// keeps the previous version.
    async fn reload(
        &self,
        job: JobId,
        entry: &ModelEntry,
        path: PathBuf,
        sink: &Arc<dyn EstimatorSink>,
    ) -> Option<String> {
        let id = &entry.metadata.id;
        if lock(&self.state).installed.as_ref() != Some(id) {
            return None;
        }
        self.change()
            .board
            .set_stage(job, Some(JobStage::Preparing));
        match self.load(id, self.catalog.config_for(path), sink).await {
            Ok(loaded) => {
                let mut state = self.change();
                if state.installed.as_ref() == Some(id) {
                    let provider = loaded.execution_provider;
                    sink.install_estimator(
                        ActiveModel {
                            id: id.clone(),
                            execution_provider: Some(provider),
                        },
                        loaded.estimator,
                    );
                    state.installed_provider = Some(provider);
                    state.variant_installed = false;
                    self.queue_variant(&mut state, id, provider);
                }
                None
            }
            Err(err) => Some(format!(
                "the new version could not be loaded, so the previous version stays active: {err}"
            )),
        }
    }

    /// Adds the result for one model to the refresh job `job` and records it
    /// on the model.
    fn record_refresh(&self, job: JobId, report: ModelRefreshReport) {
        let mut state = self.change();
        state.board.set_stage(job, None);
        let refreshed = matches!(
            report.status,
            ModelRefreshStatus::Updated | ModelRefreshStatus::UpToDate
        );
        if let Some(record) = state.record_mut(&report.id) {
            if refreshed {
                record.files = record.files.with_complete(true);
            }
            record.last_job = Some(ModelJobOutcome {
                job_id: job,
                outcome: ModelOutcome::Refresh {
                    status: report.status,
                    message: report.message.clone(),
                },
            });
        }
        state.board.add_refresh_result(job, report);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
