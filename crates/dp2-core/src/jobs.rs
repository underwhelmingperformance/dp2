// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard},
    task::{Context, Poll, Waker},
};

use derive_more::{Display, From, Into};
use serde::{Deserialize, Serialize};

use crate::{ModelDescriptor, ModelId, ModelRefreshReport};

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

/// What a [`ModelJob`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Download the model if necessary, load it, and make it active.
    SelectModel,
    /// Check every cached model against its remote source and download newer
    /// versions.
    RefreshModels,
}

/// Lifecycle state of a [`ModelJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Queued behind another job.
    Waiting,
    /// In progress.
    Running,
    /// Complete. [`ModelJob::result`] says how it ended.
    Finished,
}

/// How a finished [`ModelJob`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobResult {
    /// The job completed its work.
    Done,
    /// The job failed. [`ModelJob::message`] explains why.
    Failed,
    /// The job was cancelled, either on request or because a newer request
    /// replaced it.
    Canceled,
}

/// Download progress of a running [`ModelJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobProgress {
    /// Bytes received so far.
    pub received_bytes: u64,
    /// Total size of the download, when the server reported it.
    pub total_bytes: Option<u64>,
}

/// A model operation owned by the daemon: selecting a model or refreshing the
/// cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelJob {
    /// Identifier for following or cancelling the job.
    pub id: JobId,
    /// What the job does.
    pub kind: JobKind,
    /// The model that a [`JobKind::SelectModel`] job selects.
    pub model: Option<ModelId>,
    /// Lifecycle state.
    pub state: JobState,
    /// How the job ended, once it is [`JobState::Finished`].
    pub result: Option<JobResult>,
    /// Progress of the current download, if one is running.
    pub progress: Option<JobProgress>,
    /// Explanation of a failure or cancellation.
    pub message: Option<String>,
    /// Per-model outcomes of a finished [`JobKind::RefreshModels`] job.
    pub refresh_results: Vec<ModelRefreshReport>,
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
    state: Mutex<CellState>,
}

#[derive(Debug)]
struct CellState {
    job: ModelJob,
    version: u64,
    wakers: Vec<Waker>,
}

impl JobCell {
    fn new(job: ModelJob) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CellState {
                job,
                version: 0,
                wakers: Vec::new(),
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, CellState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn job(&self) -> ModelJob {
        self.lock().job.clone()
    }

    /// Applies `change` to the job, wakes every waiting subscriber, and
    /// returns the new state.
    fn publish(&self, change: impl FnOnce(&mut ModelJob)) -> ModelJob {
        let (job, wakers) = {
            let mut state = self.lock();
            change(&mut state.job);
            state.version += 1;
            (state.job.clone(), std::mem::take(&mut state.wakers))
        };
        for waker in wakers {
            waker.wake();
        }
        job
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
    seen: u64,
    done: bool,
}

impl JobSubscription {
    fn new(cell: Arc<JobCell>) -> Self {
        Self::with_current(cell).1
    }

    /// Returns the job's current state and a subscription to the states after
    /// it, both read under one lock so no change falls between them.
    fn with_current(cell: Arc<JobCell>) -> (ModelJob, Self) {
        let (job, seen) = {
            let state = cell.lock();
            (state.job.clone(), state.version)
        };
        let done = job.state == JobState::Finished;
        (job, Self { cell, seen, done })
    }

    /// Waits for the job to change and returns its new state. Returns `None`
    /// after the finished state has been returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobResult, JobState};
    ///
    /// # futures_executor::block_on(async {
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// let mut updates = queued.updates;
    /// board.finish(queued.job.id, JobResult::Done, None, Vec::new());
    ///
    /// let last = updates.next().await.map(|job| job.state);
    /// assert_eq!(last, Some(JobState::Finished));
    /// assert_eq!(updates.next().await, None);
    /// # });
    /// ```
    pub async fn next(&mut self) -> Option<ModelJob> {
        std::future::poll_fn(|cx| self.poll_next(cx)).await
    }

    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<ModelJob>> {
        if self.done {
            return Poll::Ready(None);
        }
        let mut state = self.cell.lock();
        if state.version == self.seen {
            if !state.wakers.iter().any(|w| w.will_wake(cx.waker())) {
                state.wakers.push(cx.waker().clone());
            }
            return Poll::Pending;
        }
        self.seen = state.version;
        self.done = state.job.state == JobState::Finished;
        Poll::Ready(Some(state.job.clone()))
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
#[derive(Debug, Default)]
pub struct JobBoard {
    next_id: u64,
    active: BTreeMap<JobId, Arc<JobCell>>,
}

impl JobBoard {
    /// Creates an empty board.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::JobBoard;
    ///
    /// let board = JobBoard::new();
    /// assert!(board.jobs().is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a new [`JobState::Waiting`] job and returns it with a
    /// subscription to its later states.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobState, ModelId};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::SelectModel, Some(ModelId::new("s")));
    /// assert_eq!(queued.job.state, JobState::Waiting);
    /// ```
    pub fn create(&mut self, kind: JobKind, model: Option<ModelId>) -> JobHandle {
        let job = self.new_job(kind, model, JobState::Waiting, None);
        let cell = JobCell::new(job.clone());
        self.active.insert(job.id, Arc::clone(&cell));
        JobHandle {
            job,
            updates: JobSubscription::new(cell),
        }
    }

    /// Records a job that is finished with [`JobResult::Done`] as soon as it
    /// is created, for a request that needs no work, and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobResult, ModelId};
    ///
    /// # futures_executor::block_on(async {
    /// let mut board = JobBoard::new();
    /// let mut done = board.create_done(JobKind::SelectModel, Some(ModelId::new("s")));
    /// assert_eq!(done.job.result, Some(JobResult::Done));
    /// assert_eq!(done.updates.next().await, None);
    /// assert!(board.jobs().is_empty());
    /// # });
    /// ```
    pub fn create_done(&mut self, kind: JobKind, model: Option<ModelId>) -> JobHandle {
        let job = self.new_job(kind, model, JobState::Finished, Some(JobResult::Done));
        JobHandle {
            updates: JobSubscription::new(JobCell::new(job.clone())),
            job,
        }
    }

    fn new_job(
        &mut self,
        kind: JobKind,
        model: Option<ModelId>,
        state: JobState,
        result: Option<JobResult>,
    ) -> ModelJob {
        self.next_id += 1;
        ModelJob {
            id: JobId(self.next_id),
            kind,
            model,
            state,
            result,
            progress: None,
            message: None,
            refresh_results: Vec::new(),
        }
    }

    /// Returns the unfinished job with `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(board.get(queued.job.id), Some(queued.job));
    /// ```
    #[must_use]
    pub fn get(&self, id: JobId) -> Option<ModelJob> {
        self.active.get(&id).map(|cell| cell.job())
    }

    /// Returns the current state of the unfinished job `id` with a
    /// subscription to its later states.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobId, JobKind};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(board.watch(queued.job.id).map(|h| h.job), Some(queued.job));
    /// assert!(board.watch(JobId::from(9)).is_none());
    /// ```
    #[must_use]
    pub fn watch(&self, id: JobId) -> Option<JobHandle> {
        let (job, updates) = JobSubscription::with_current(Arc::clone(self.active.get(&id)?));
        Some(JobHandle { job, updates })
    }

    /// Marks an unfinished job as [`JobState::Running`] and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobState};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(
    ///     board.start(queued.job.id).map(|j| j.state),
    ///     Some(JobState::Running)
    /// );
    /// ```
    pub fn start(&mut self, id: JobId) -> Option<ModelJob> {
        let cell = self.active.get(&id)?;
        Some(cell.publish(|job| job.state = JobState::Running))
    }

    /// Records download progress for an unfinished job and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobProgress};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// let progress = JobProgress {
    ///     received_bytes: 10,
    ///     total_bytes: Some(100),
    /// };
    /// assert_eq!(
    ///     board
    ///         .set_progress(queued.job.id, Some(progress))
    ///         .and_then(|j| j.progress),
    ///     Some(progress)
    /// );
    /// ```
    pub fn set_progress(&mut self, id: JobId, progress: Option<JobProgress>) -> Option<ModelJob> {
        let cell = self.active.get(&id)?;
        Some(cell.publish(|job| job.progress = progress))
    }

    /// Finishes an unfinished job with `result`, removes it from the board,
    /// and returns its final state. Subscribers still receive that state.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobResult, JobState};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// let finished = board.finish(
    ///     queued.job.id,
    ///     JobResult::Failed,
    ///     Some("offline".into()),
    ///     Vec::new(),
    /// );
    /// assert_eq!(
    ///     finished.map(|j| (j.state, j.result)),
    ///     Some((JobState::Finished, Some(JobResult::Failed)))
    /// );
    /// assert!(board.jobs().is_empty());
    /// ```
    pub fn finish(
        &mut self,
        id: JobId,
        result: JobResult,
        message: Option<String>,
        refresh_results: Vec<ModelRefreshReport>,
    ) -> Option<ModelJob> {
        let cell = self.active.remove(&id)?;
        Some(cell.publish(|job| {
            job.state = JobState::Finished;
            job.result = Some(result);
            job.progress = None;
            job.message = message;
            job.refresh_results = refresh_results;
        }))
    }

    /// Returns the unfinished job that selects `model`, if there is one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, ModelId};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::SelectModel, Some(ModelId::new("b")));
    /// assert_eq!(
    ///     board.active_job_for(&ModelId::new("b")),
    ///     Some(queued.job.id)
    /// );
    /// ```
    #[must_use]
    pub fn active_job_for(&self, model: &ModelId) -> Option<JobId> {
        self.jobs()
            .into_iter()
            .find(|job| job.model.as_ref() == Some(model))
            .map(|job| job.id)
    }

    /// Returns the unfinished jobs of `kind`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind};
    ///
    /// let mut board = JobBoard::new();
    /// board.create(JobKind::RefreshModels, None);
    /// assert_eq!(board.active_of_kind(JobKind::SelectModel), Vec::new());
    /// ```
    #[must_use]
    pub fn active_of_kind(&self, kind: JobKind) -> Vec<JobId> {
        self.jobs()
            .into_iter()
            .filter(|job| job.kind == kind)
            .map(|job| job.id)
            .collect()
    }

    /// Returns the unfinished jobs in creation order.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind};
    ///
    /// let mut board = JobBoard::new();
    /// let queued = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(board.jobs(), vec![queued.job]);
    /// ```
    #[must_use]
    pub fn jobs(&self) -> Vec<ModelJob> {
        self.active.values().map(|cell| cell.job()).collect()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn subscribers_skip_to_the_latest_state_and_end_after_finishing() {
        futures_executor::block_on(async {
            let mut board = JobBoard::new();
            let queued = board.create(JobKind::RefreshModels, None);
            let id = queued.job.id;
            let mut updates = queued.updates;

            board.start(id);
            let running = updates.next().await;
            board.set_progress(
                id,
                Some(JobProgress {
                    received_bytes: 1,
                    total_bytes: Some(4),
                }),
            );
            board.set_progress(
                id,
                Some(JobProgress {
                    received_bytes: 4,
                    total_bytes: Some(4),
                }),
            );
            let latest = updates.next().await.and_then(|job| job.progress);
            let finished = board.finish(id, JobResult::Done, None, Vec::new());

            assert_eq!(
                (
                    running.map(|job| job.state),
                    latest,
                    updates.next().await,
                    updates.next().await,
                    board.jobs(),
                ),
                (
                    Some(JobState::Running),
                    Some(JobProgress {
                        received_bytes: 4,
                        total_bytes: Some(4),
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
        let queued = board.create(JobKind::RefreshModels, None);
        let id = queued.job.id;
        let mut updates = queued.updates;

        let reader = std::thread::spawn(move || futures_executor::block_on(updates.next()));
        board.finish(id, JobResult::Canceled, None, Vec::new());
        let seen = reader
            .join()
            .expect("subscriber thread panicked")
            .map(|job| job.result);

        assert_eq!(seen, Some(Some(JobResult::Canceled)));
    }
}
