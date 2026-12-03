// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    num::ParseIntError,
    str::FromStr,
    sync::{Arc, Mutex, MutexGuard},
};

use derive_more::{Display, From, Into};
use serde::{Deserialize, Serialize};

use crate::{ChangeNotifier, ChangeSubscription, ModelDescriptor, ModelId, ModelRefreshReport};

/// Numeric identifier of a [`ModelJob`], unique for the lifetime of the
/// daemon.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Display,
    From,
    Into,
    Serialize,
    Deserialize,
)]
pub struct JobId(u64);

/// Parses a job id written as a decimal number.
///
/// # Errors
///
/// Returns [`ParseIntError`] if `raw` is not a non-negative whole number.
///
/// # Examples
///
/// ```
/// use dp2_core::JobId;
///
/// assert_eq!("7".parse::<JobId>()?, JobId::from(7));
/// # Ok::<(), std::num::ParseIntError>(())
/// ```
impl FromStr for JobId {
    type Err = ParseIntError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        raw.parse().map(Self)
    }
}

/// What a [`ModelJob`] does, without the model. Clients receive this summary
/// of the job's [`JobTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Download the model if necessary, load it, and make it active.
    SelectModel,
    /// Download the model and select it for loading on demand if there is no
    /// selection.
    DownloadModel,
    /// Check every cached model against its remote source and download newer
    /// versions.
    RefreshModels,
    /// Start the process that runs the installed model again after it failed.
    RestartModel,
    /// Make a variant of the installed model for its backend, and switch to
    /// it once it passes its check.
    MakeVariant,
}

/// What a [`ModelJob`] does, and to which model.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobTarget {
    /// Download the model if necessary, load it, and make it active.
    SelectModel(ModelId),
    /// Download the model and select it for loading on demand if there is
    /// no installed, selected or pending model.
    DownloadModel(ModelId),
    /// Check every cached model against its remote source and download newer
    /// versions.
    RefreshModels,
    /// Start the process that runs the installed model again after it failed.
    /// The process restarts itself, and the job reports the restart.
    RestartModel(ModelId),
    /// Make a variant of the installed model for its backend, and switch to
    /// it once it passes its check.
    MakeVariant(ModelId),
}

impl JobTarget {
    /// Returns what the job does, without the model.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobKind, JobTarget, ModelId};
    ///
    /// let target = JobTarget::SelectModel(ModelId::new("s"));
    /// assert_eq!(target.kind(), JobKind::SelectModel);
    /// ```
    #[must_use]
    pub const fn kind(&self) -> JobKind {
        match self {
            Self::SelectModel(_) => JobKind::SelectModel,
            Self::DownloadModel(_) => JobKind::DownloadModel,
            Self::RefreshModels => JobKind::RefreshModels,
            Self::RestartModel(_) => JobKind::RestartModel,
            Self::MakeVariant(_) => JobKind::MakeVariant,
        }
    }

    /// Returns the model that the job works on, if the job has one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobTarget, ModelId};
    ///
    /// let model = ModelId::new("s");
    /// assert_eq!(JobTarget::SelectModel(model.clone()).model(), Some(&model));
    /// assert_eq!(JobTarget::RefreshModels.model(), None);
    /// ```
    #[must_use]
    pub const fn model(&self) -> Option<&ModelId> {
        match self {
            Self::SelectModel(model)
            | Self::DownloadModel(model)
            | Self::RestartModel(model)
            | Self::MakeVariant(model) => Some(model),
            Self::RefreshModels => None,
        }
    }
}

/// Lifecycle state of a [`ModelJob`]. Clients receive this summary of the
/// job's [`JobPhase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Queued behind another job.
    Waiting,
    /// In progress.
    Running,
    /// Complete.
    Finished,
}

/// How a finished [`ModelJob`] ended. Clients receive this summary of the
/// job's [`JobEnd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobResult {
    /// The job completed its work.
    Done,
    /// The job failed.
    Failed,
    /// The job was cancelled, either on request or because a newer request
    /// replaced it.
    Canceled,
}

/// How a finished [`ModelJob`] ended, with the explanation of a failure or
/// cancellation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobEnd {
    /// The job completed its work.
    Done,
    /// The job failed.
    Failed {
        /// Why the job failed.
        message: String,
    },
    /// The job was cancelled, either on request or because a newer request
    /// replaced it.
    Canceled {
        /// Why the job was cancelled.
        reason: String,
    },
}

impl JobEnd {
    /// Returns how the job ended, without the explanation.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobEnd, JobResult};
    ///
    /// let end = JobEnd::Failed {
    ///     message: "offline".into(),
    /// };
    /// assert_eq!(end.result(), JobResult::Failed);
    /// ```
    #[must_use]
    pub const fn result(&self) -> JobResult {
        match self {
            Self::Done => JobResult::Done,
            Self::Failed { .. } => JobResult::Failed,
            Self::Canceled { .. } => JobResult::Canceled,
        }
    }

    /// Returns the explanation of a failure or cancellation.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::JobEnd;
    ///
    /// let end = JobEnd::Canceled {
    ///     reason: "replaced".into(),
    /// };
    /// assert_eq!(end.message(), Some("replaced"));
    /// assert_eq!(JobEnd::Done.message(), None);
    /// ```
    #[must_use]
    pub fn message(&self) -> Option<&str> {
        match self {
            Self::Done => None,
            Self::Failed { message } => Some(message),
            Self::Canceled { reason } => Some(reason),
        }
    }
}

/// Download progress of a running [`ModelJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobProgress {
    /// Bytes received so far.
    pub received_bytes: u64,
    /// Total size of the download, when the server reported it.
    pub total_bytes: Option<u64>,
}

/// What a running model job is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStage {
    /// Fetching the model file. Byte counts may be unavailable.
    Downloading(Option<JobProgress>),
    /// Loading the model into an inference session.
    Preparing,
    /// Building or checking a model variant.
    Optimising,
}

/// Where a [`ModelJob`] is in its lifecycle. A job moves from waiting to
/// running to finished, and a waiting job can also finish directly when it is
/// cancelled.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPhase {
    /// Queued behind another job.
    Waiting,
    /// In progress.
    Running {
        /// Current work, if the job has started a stage.
        stage: Option<JobStage>,
    },
    /// Complete.
    Finished(JobEnd),
}

impl JobPhase {
    /// Returns the lifecycle state, without progress or the job's end.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobEnd, JobPhase, JobState};
    ///
    /// assert_eq!(JobPhase::Finished(JobEnd::Done).state(), JobState::Finished);
    /// ```
    #[must_use]
    pub const fn state(&self) -> JobState {
        match self {
            Self::Waiting => JobState::Waiting,
            Self::Running { .. } => JobState::Running,
            Self::Finished(_) => JobState::Finished,
        }
    }

    /// Returns the current stage of a running job, if known.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobPhase, JobStage};
    ///
    /// let phase = JobPhase::Running {
    ///     stage: Some(JobStage::Preparing),
    /// };
    /// assert_eq!(phase.stage(), Some(JobStage::Preparing));
    /// ```
    #[must_use]
    pub const fn stage(&self) -> Option<JobStage> {
        match self {
            Self::Running { stage } => *stage,
            Self::Waiting | Self::Finished(_) => None,
        }
    }

    /// Returns the progress of the current download, if the job is running
    /// one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobPhase, JobProgress, JobStage};
    ///
    /// let progress = JobProgress {
    ///     received_bytes: 1,
    ///     total_bytes: None,
    /// };
    /// let phase = JobPhase::Running {
    ///     stage: Some(JobStage::Downloading(Some(progress))),
    /// };
    /// assert_eq!(phase.progress(), Some(progress));
    /// assert_eq!(JobPhase::Waiting.progress(), None);
    /// ```
    #[must_use]
    pub const fn progress(&self) -> Option<JobProgress> {
        match self.stage() {
            Some(JobStage::Downloading(progress)) => progress,
            _ => None,
        }
    }

    /// Returns how the job ended, once it has finished.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobEnd, JobPhase};
    ///
    /// assert_eq!(JobPhase::Finished(JobEnd::Done).end(), Some(&JobEnd::Done));
    /// assert_eq!(JobPhase::Waiting.end(), None);
    /// ```
    #[must_use]
    pub const fn end(&self) -> Option<&JobEnd> {
        match self {
            Self::Finished(end) => Some(end),
            Self::Waiting | Self::Running { .. } => None,
        }
    }
}

/// A model operation owned by the daemon: selecting a model or refreshing the
/// cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelJob {
    /// Identifier for following or cancelling the job.
    pub id: JobId,
    /// What the job does.
    pub target: JobTarget,
    /// Where the job is in its lifecycle.
    pub phase: JobPhase,
    /// For a [`JobTarget::RefreshModels`] job, the result for each model that
    /// it has checked so far, in the order it checked them. A refresh that is
    /// cancelled keeps the results that it had. Other jobs have none.
    pub refresh_results: Vec<ModelRefreshReport>,
}

impl ModelJob {
    /// Whether the job has finished.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, ());
    /// assert!(!queued.job.is_finished());
    /// ```
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self.phase, JobPhase::Finished(_))
    }
}

/// Whether the daemon may download models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadPolicy {
    /// Models are downloaded when they are needed.
    #[default]
    Allowed,
    /// The user turned downloads off, and can turn them on again.
    Off,
    /// Downloads are off and cannot be turned on, because the daemon was
    /// started with `--no-auto-download` or has no model cache.
    Locked,
}

impl DownloadPolicy {
    /// Whether models may be downloaded.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DownloadPolicy;
    ///
    /// assert!(DownloadPolicy::Allowed.allows_downloads());
    /// assert!(!DownloadPolicy::Locked.allows_downloads());
    /// ```
    #[must_use]
    pub const fn allows_downloads(self) -> bool {
        matches!(self, Self::Allowed)
    }
}

/// The selectable models of a daemon and its unfinished model jobs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelsSnapshot {
    /// Selectable models.
    pub models: Vec<ModelDescriptor>,
    /// Unfinished jobs in creation order.
    pub jobs: Vec<ModelJob>,
    /// Whether the daemon may download models. While it may not, a
    /// [`crate::ModelState::Remote`] model cannot be selected and the cache
    /// cannot be refreshed.
    pub downloads: DownloadPolicy,
}

/// The latest state of one job, shared between the board and subscribers.
#[derive(Debug)]
struct JobCell {
    job: Mutex<ModelJob>,
    changes: ChangeNotifier,
}

impl JobCell {
    fn new(job: ModelJob) -> Arc<Self> {
        Arc::new(Self {
            job: Mutex::new(job),
            changes: ChangeNotifier::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, ModelJob> {
        self.job
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn job(&self) -> ModelJob {
        self.lock().clone()
    }

    /// Applies `change` to the job. If `change` returns true, wakes every
    /// waiting subscriber and returns the new state. If it returns false, the
    /// change is not allowed in the job's current phase, and `change` must
    /// have left the job as it was.
    fn update(&self, change: impl FnOnce(&mut ModelJob) -> bool) -> Option<ModelJob> {
        let mut job = self.lock();
        if !change(&mut job) {
            return None;
        }
        // The change is recorded while the job is locked. A subscription
        // that reads the job under the same lock therefore starts after
        // exactly the changes that it has read.
        self.changes.notify();
        Some(job.clone())
    }
}

/// Receives the states of one model job, ending with its finished state.
///
/// Each call to [`JobSubscription::next`] returns the job's latest state once
/// it differs from the state returned before, so a slow reader skips
/// intermediate progress but never misses the finished state. The
/// subscription keeps the job's state alive after the job leaves the
/// [`JobBoard`].
#[derive(Debug, Clone)]
pub struct JobSubscription {
    cell: Arc<JobCell>,
    changes: ChangeSubscription,
    done: bool,
}

impl JobSubscription {
    fn new(cell: Arc<JobCell>) -> Self {
        Self::with_current(cell).1
    }

    /// Returns the job's current state and a subscription to the states after
    /// it, both read under one lock so no change falls between them.
    fn with_current(cell: Arc<JobCell>) -> (ModelJob, Self) {
        let (job, changes) = {
            let job = cell.lock();
            (job.clone(), cell.changes.subscribe())
        };
        let done = job.is_finished();
        let subscription = Self {
            cell,
            changes,
            done,
        };
        (job, subscription)
    }

    /// Waits for the job to change and returns its new state. Returns `None`
    /// after the finished state has been returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobEnd, JobPhase, JobTarget};
    ///
    /// # futures_executor::block_on(async {
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, ());
    /// let mut updates = queued.updates;
    /// board.finish(queued.job.id, JobEnd::Done);
    ///
    /// let last = updates.next().await.map(|job| job.phase);
    /// assert_eq!(last, Some(JobPhase::Finished(JobEnd::Done)));
    /// assert_eq!(updates.next().await, None);
    /// # });
    /// ```
    pub async fn next(&mut self) -> Option<ModelJob> {
        if self.done {
            return None;
        }
        self.changes.changed().await;
        let job = self.cell.job();
        self.done = job.is_finished();
        Some(job)
    }
}

/// A job's current state and a subscription to its later states.
#[derive(Debug)]
pub struct JobHandle {
    /// The job's state when the handle was created.
    pub job: ModelJob,
    /// Later states of the job, ending with its finished state. The
    /// subscription ends at once if `job` is already finished.
    pub updates: JobSubscription,
}

/// Assigns job identifiers and tracks unfinished jobs for a model controller.
/// Each change is published to the job's subscribers, and a finished job
/// leaves the board.
///
/// The board keeps a value of type `T` with each unfinished job, such as the
/// handle that cancels it, and drops the value when the job finishes.
#[derive(Debug)]
pub struct JobBoard<T = ()> {
    next_id: u64,
    active: BTreeMap<JobId, ActiveJob<T>>,
}

#[derive(Debug)]
struct ActiveJob<T> {
    cell: Arc<JobCell>,
    data: T,
}

impl<T> Default for JobBoard<T> {
    fn default() -> Self {
        Self {
            next_id: 0,
            active: BTreeMap::new(),
        }
    }
}

impl<T> JobBoard<T> {
    /// Creates an empty board.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::JobBoard;
    ///
    /// let board: JobBoard = JobBoard::new();
    /// assert!(board.jobs().is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a new waiting job with `data` and returns the job with a
    /// subscription to its later states.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobPhase, JobTarget, ModelId};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::SelectModel(ModelId::new("s")), ());
    /// assert_eq!(queued.job.phase, JobPhase::Waiting);
    /// ```
    pub fn create(&mut self, target: JobTarget, data: T) -> JobHandle {
        let job = self.new_job(target, JobPhase::Waiting);
        let cell = JobCell::new(job.clone());
        self.active.insert(
            job.id,
            ActiveJob {
                cell: Arc::clone(&cell),
                data,
            },
        );
        JobHandle {
            job,
            updates: JobSubscription::new(cell),
        }
    }

    /// Records a job that is finished with [`JobEnd::Done`] as soon as it is
    /// created, for a request that needs no work, and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobEnd, JobPhase, JobTarget, ModelId};
    ///
    /// # futures_executor::block_on(async {
    /// let mut board: JobBoard = JobBoard::new();
    /// let mut done = board.create_done(JobTarget::SelectModel(ModelId::new("s")));
    /// assert_eq!(done.job.phase, JobPhase::Finished(JobEnd::Done));
    /// assert_eq!(done.updates.next().await, None);
    /// assert!(board.jobs().is_empty());
    /// # });
    /// ```
    pub fn create_done(&mut self, target: JobTarget) -> JobHandle {
        let job = self.new_job(target, JobPhase::Finished(JobEnd::Done));
        JobHandle {
            updates: JobSubscription::new(JobCell::new(job.clone())),
            job,
        }
    }

    fn new_job(&mut self, target: JobTarget, phase: JobPhase) -> ModelJob {
        self.next_id += 1;
        ModelJob {
            id: JobId(self.next_id),
            target,
            phase,
            refresh_results: Vec::new(),
        }
    }

    /// Returns the unfinished job with `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, ());
    /// assert_eq!(board.get(queued.job.id), Some(queued.job));
    /// ```
    #[must_use]
    pub fn get(&self, id: JobId) -> Option<ModelJob> {
        self.active.get(&id).map(|active| active.cell.job())
    }

    /// Returns the value kept with the unfinished job `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, "cancel handle");
    /// assert_eq!(board.data(queued.job.id), Some(&"cancel handle"));
    /// ```
    #[must_use]
    pub fn data(&self, id: JobId) -> Option<&T> {
        self.active.get(&id).map(|active| &active.data)
    }

    /// Returns the current state of the unfinished job `id` with a
    /// subscription to its later states.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobId, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, ());
    /// assert_eq!(board.watch(queued.job.id).map(|h| h.job), Some(queued.job));
    /// assert!(board.watch(JobId::from(9)).is_none());
    /// ```
    #[must_use]
    pub fn watch(&self, id: JobId) -> Option<JobHandle> {
        let cell = Arc::clone(&self.active.get(&id)?.cell);
        let (job, updates) = JobSubscription::with_current(cell);
        Some(JobHandle { job, updates })
    }

    /// Starts the waiting job `id` and returns it. Returns `None`, and
    /// changes nothing, if no waiting job has `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobPhase, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let id = board.create(JobTarget::RefreshModels, ()).job.id;
    /// assert_eq!(
    ///     board.start(id).map(|job| job.phase),
    ///     Some(JobPhase::Running { stage: None })
    /// );
    /// assert_eq!(board.start(id), None);
    /// ```
    pub fn start(&mut self, id: JobId) -> Option<ModelJob> {
        self.active.get(&id)?.cell.update(|job| {
            if job.phase != JobPhase::Waiting {
                return false;
            }
            job.phase = JobPhase::Running { stage: None };
            true
        })
    }

    /// Records download progress for the running job `id`, or the end of a
    /// download with `None`, and returns the job. Returns `None`, and changes
    /// nothing, if no running job has `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobProgress, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let id = board.create(JobTarget::RefreshModels, ()).job.id;
    /// let progress = JobProgress {
    ///     received_bytes: 10,
    ///     total_bytes: Some(100),
    /// };
    /// assert_eq!(board.set_progress(id, Some(progress)), None);
    /// board.start(id);
    /// assert_eq!(
    ///     board
    ///         .set_progress(id, Some(progress))
    ///         .and_then(|job| job.phase.progress()),
    ///     Some(progress)
    /// );
    /// ```
    pub fn set_progress(&mut self, id: JobId, progress: Option<JobProgress>) -> Option<ModelJob> {
        self.set_stage(
            id,
            progress.map(|progress| JobStage::Downloading(Some(progress))),
        )
    }

    /// Records the current stage of the running job `id` and returns the job.
    /// Returns `None` if the job is no longer running or the stage is
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobStage, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let id = board.create(JobTarget::RefreshModels, ()).job.id;
    /// board.start(id);
    /// let job = board.set_stage(id, Some(JobStage::Preparing));
    /// assert_eq!(
    ///     job.and_then(|job| job.phase.stage()),
    ///     Some(JobStage::Preparing)
    /// );
    /// ```
    pub fn set_stage(&mut self, id: JobId, stage: Option<JobStage>) -> Option<ModelJob> {
        self.active.get(&id)?.cell.update(|job| {
            let JobPhase::Running { stage: current } = &mut job.phase else {
                return false;
            };
            if *current == stage {
                return false;
            }
            *current = stage;
            true
        })
    }

    /// Adds the result for one model to the running refresh job `id` and
    /// returns the job. Returns `None`, and changes nothing, if no running
    /// refresh job has `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget, ModelId, ModelRefreshReport, ModelRefreshStatus};
    ///
    /// let mut board = JobBoard::new();
    /// let id = board.create(JobTarget::RefreshModels, ()).job.id;
    /// board.start(id);
    /// let report = ModelRefreshReport {
    ///     id: ModelId::new("s"),
    ///     status: ModelRefreshStatus::UpToDate,
    ///     message: None,
    /// };
    /// assert_eq!(
    ///     board
    ///         .add_refresh_result(id, report.clone())
    ///         .map(|job| job.refresh_results),
    ///     Some(vec![report])
    /// );
    /// ```
    pub fn add_refresh_result(
        &mut self,
        id: JobId,
        report: ModelRefreshReport,
    ) -> Option<ModelJob> {
        self.active.get(&id)?.cell.update(|job| {
            let running = matches!(job.phase, JobPhase::Running { .. });
            if job.target != JobTarget::RefreshModels || !running {
                return false;
            }
            job.refresh_results.push(report);
            true
        })
    }

    /// Finishes the unfinished job `id` with `end`, removes it from the
    /// board, and returns its final state. Subscribers still receive that
    /// state.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobEnd, JobPhase, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let id = board.create(JobTarget::RefreshModels, ()).job.id;
    /// let failed = JobEnd::Failed {
    ///     message: "offline".into(),
    /// };
    /// assert_eq!(
    ///     board.finish(id, failed.clone()).map(|job| job.phase),
    ///     Some(JobPhase::Finished(failed))
    /// );
    /// assert!(board.jobs().is_empty());
    /// ```
    pub fn finish(&mut self, id: JobId, end: JobEnd) -> Option<ModelJob> {
        let active = self.active.remove(&id)?;
        active.cell.update(|job| {
            job.phase = JobPhase::Finished(end);
            true
        })
    }

    /// Returns the unfinished job that works on `model`, if there is one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget, ModelId};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::SelectModel(ModelId::new("b")), ());
    /// assert_eq!(
    ///     board.active_job_for(&ModelId::new("b")),
    ///     Some(queued.job.id)
    /// );
    /// ```
    #[must_use]
    pub fn active_job_for(&self, model: &ModelId) -> Option<JobId> {
        self.jobs()
            .into_iter()
            .find(|job| job.target.model() == Some(model))
            .map(|job| job.id)
    }

    /// Returns the unfinished jobs of `kind`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// board.create(JobTarget::RefreshModels, ());
    /// assert_eq!(board.active_of_kind(JobKind::SelectModel), Vec::new());
    /// ```
    #[must_use]
    pub fn active_of_kind(&self, kind: JobKind) -> Vec<JobId> {
        self.jobs()
            .into_iter()
            .filter(|job| job.target.kind() == kind)
            .map(|job| job.id)
            .collect()
    }

    /// Returns the unfinished jobs in creation order.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, ());
    /// assert_eq!(board.jobs(), vec![queued.job]);
    /// ```
    #[must_use]
    pub fn jobs(&self) -> Vec<ModelJob> {
        self.active
            .values()
            .map(|active| active.cell.job())
            .collect()
    }

    /// Returns the unfinished jobs in creation order, each with its value.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobTarget};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobTarget::RefreshModels, 7);
    /// assert_eq!(board.entries(), vec![(queued.job, &7)]);
    /// ```
    #[must_use]
    pub fn entries(&self) -> Vec<(ModelJob, &T)> {
        self.active
            .values()
            .map(|active| (active.cell.job(), &active.data))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::ModelRefreshStatus;

    const fn progress(received_bytes: u64) -> JobProgress {
        JobProgress {
            received_bytes,
            total_bytes: Some(4),
        }
    }

    #[test]
    fn subscribers_skip_to_the_latest_state_and_end_after_finishing() {
        futures_executor::block_on(async {
            let mut board = JobBoard::new();
            let queued = board.create(JobTarget::RefreshModels, ());
            let id = queued.job.id;
            let mut updates = queued.updates;

            board.start(id);
            let running = updates.next().await.map(|job| job.phase);
            board.set_progress(id, Some(progress(1)));
            board.set_progress(id, Some(progress(4)));
            let latest = updates.next().await.map(|job| job.phase);
            let finished = board.finish(id, JobEnd::Done);

            assert_eq!(
                (
                    running,
                    latest,
                    updates.next().await,
                    updates.next().await,
                    board.jobs(),
                ),
                (
                    Some(JobPhase::Running { stage: None }),
                    Some(JobPhase::Running {
                        stage: Some(JobStage::Downloading(Some(progress(4)))),
                    }),
                    finished,
                    None,
                    Vec::new(),
                )
            );
        });
    }

    #[test]
    fn waiting_subscriber_is_woken_by_a_change_from_another_thread() {
        let mut board = JobBoard::new();
        let queued = board.create(JobTarget::RefreshModels, ());
        let id = queued.job.id;
        let mut updates = queued.updates;
        let canceled = JobEnd::Canceled {
            reason: "stop".into(),
        };

        let reader = std::thread::spawn(move || futures_executor::block_on(updates.next()));
        board.finish(id, canceled.clone());
        let seen = reader
            .join()
            .expect("subscriber thread panicked")
            .map(|job| job.phase);

        assert_eq!(seen, Some(JobPhase::Finished(canceled)));
    }

    /// The board rejects changes that the current phase forbids. Subscribers
    /// continue waiting for a change.
    #[rstest]
    #[case::start_twice(true, |board: &mut JobBoard, id| board.start(id))]
    #[case::progress_while_waiting(false, |board: &mut JobBoard, id| {
        board.set_progress(id, Some(progress(1)))
    })]
    #[case::refresh_result_while_waiting(false, |board: &mut JobBoard, id| {
        board.add_refresh_result(id, ModelRefreshReport {
            id: ModelId::new("s"),
            status: ModelRefreshStatus::UpToDate,
            message: None,
        })
    })]
    fn a_change_that_the_phase_does_not_allow_is_refused(
        #[case] started: bool,
        #[case] change: fn(&mut JobBoard, JobId) -> Option<ModelJob>,
    ) {
        let mut board = JobBoard::new();
        let id = board.create(JobTarget::RefreshModels, ()).job.id;
        if started {
            board.start(id);
        }
        let mut updates = board.watch(id).expect("the job is unfinished").updates;
        let before = board.get(id);

        let refused = change(&mut board, id);
        let published = pin!(updates.next())
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_ready();

        assert_eq!((refused, board.get(id), published), (None, before, false));
    }

    #[test]
    fn a_selection_job_takes_no_refresh_results() {
        let mut board = JobBoard::new();
        let id = board
            .create(JobTarget::SelectModel(ModelId::new("s")), ())
            .job
            .id;
        board.start(id);

        let refused = board.add_refresh_result(
            id,
            ModelRefreshReport {
                id: ModelId::new("s"),
                status: ModelRefreshStatus::UpToDate,
                message: None,
            },
        );

        assert_eq!(
            (refused, board.get(id).map(|job| job.refresh_results)),
            (None, Some(Vec::new()))
        );
    }
}
