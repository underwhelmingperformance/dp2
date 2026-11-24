// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, VecDeque};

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

/// The selectable models of a daemon and its model jobs.
///
/// `jobs` lists unfinished jobs followed by recently finished ones, so a client
/// that subscribes just after a job finishes can still read its result.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelsSnapshot {
    /// Selectable models.
    pub models: Vec<ModelDescriptor>,
    /// Unfinished and recently finished jobs.
    pub jobs: Vec<ModelJob>,
}

/// Number of finished jobs that [`JobBoard`] keeps for late subscribers.
const FINISHED_HISTORY: usize = 32;

/// Assigns job identifiers and tracks job state for a model controller.
///
/// The board only records state. Callers run the work and notify observers.
#[derive(Debug, Default)]
pub struct JobBoard {
    next_id: u64,
    active: BTreeMap<JobId, ModelJob>,
    finished: VecDeque<ModelJob>,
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

    /// Records a new [`JobState::Waiting`] job and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobState, ModelId};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::SelectModel, Some(ModelId::new("s")));
    /// assert_eq!(job.state, JobState::Waiting);
    /// ```
    pub fn create(&mut self, kind: JobKind, model: Option<ModelId>) -> ModelJob {
        self.next_id += 1;
        let job = ModelJob {
            id: JobId(self.next_id),
            kind,
            model,
            state: JobState::Waiting,
            result: None,
            progress: None,
            message: None,
            refresh_results: Vec::new(),
        };
        self.active.insert(job.id, job.clone());
        job
    }

    /// Returns the job with `id`, whether unfinished or recently finished.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(board.get(job.id), Some(&job));
    /// ```
    #[must_use]
    pub fn get(&self, id: JobId) -> Option<&ModelJob> {
        self.active
            .get(&id)
            .or_else(|| self.finished.iter().find(|job| job.id == id))
    }

    /// Marks an unfinished job as [`JobState::Running`] and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobState};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(
    ///     board.start(job.id).map(|j| j.state),
    ///     Some(JobState::Running)
    /// );
    /// ```
    pub fn start(&mut self, id: JobId) -> Option<ModelJob> {
        let job = self.active.get_mut(&id)?;
        job.state = JobState::Running;
        Some(job.clone())
    }

    /// Records download progress for an unfinished job and returns it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobProgress};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::RefreshModels, None);
    /// let progress = JobProgress {
    ///     received_bytes: 10,
    ///     total_bytes: Some(100),
    /// };
    /// assert_eq!(
    ///     board
    ///         .set_progress(job.id, Some(progress))
    ///         .and_then(|j| j.progress),
    ///     Some(progress)
    /// );
    /// ```
    pub fn set_progress(&mut self, id: JobId, progress: Option<JobProgress>) -> Option<ModelJob> {
        let job = self.active.get_mut(&id)?;
        job.progress = progress;
        Some(job.clone())
    }

    /// Finishes an unfinished job with `result` and returns it. The job moves
    /// to the history of recently finished jobs.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, JobResult, JobState};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::RefreshModels, None);
    /// let finished = board.finish(
    ///     job.id,
    ///     JobResult::Failed,
    ///     Some("offline".into()),
    ///     Vec::new(),
    /// );
    /// assert_eq!(
    ///     finished.map(|j| (j.state, j.result)),
    ///     Some((JobState::Finished, Some(JobResult::Failed)))
    /// );
    /// ```
    pub fn finish(
        &mut self,
        id: JobId,
        result: JobResult,
        message: Option<String>,
        refresh_results: Vec<ModelRefreshReport>,
    ) -> Option<ModelJob> {
        let mut job = self.active.remove(&id)?;
        job.state = JobState::Finished;
        job.result = Some(result);
        job.progress = None;
        job.message = message;
        job.refresh_results = refresh_results;
        if self.finished.len() == FINISHED_HISTORY {
            self.finished.pop_front();
        }
        self.finished.push_back(job.clone());
        Some(job)
    }

    /// Returns the unfinished job that selects `model`, if there is one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind, ModelId};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::SelectModel, Some(ModelId::new("b")));
    /// assert_eq!(board.active_job_for(&ModelId::new("b")), Some(job.id));
    /// ```
    #[must_use]
    pub fn active_job_for(&self, model: &ModelId) -> Option<JobId> {
        self.active
            .values()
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
        self.active
            .values()
            .filter(|job| job.kind == kind)
            .map(|job| job.id)
            .collect()
    }

    /// Returns unfinished jobs in creation order, followed by recently
    /// finished jobs in order of completion.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{JobBoard, JobKind};
    ///
    /// let mut board = JobBoard::new();
    /// let job = board.create(JobKind::RefreshModels, None);
    /// assert_eq!(board.jobs(), vec![job]);
    /// ```
    #[must_use]
    pub fn jobs(&self) -> Vec<ModelJob> {
        self.active
            .values()
            .chain(self.finished.iter())
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn finished_jobs_move_to_bounded_history() {
        let mut board = JobBoard::new();
        let first = board.create(JobKind::RefreshModels, None);
        for _ in 0..FINISHED_HISTORY {
            let job = board.create(JobKind::RefreshModels, None);
            board.finish(job.id, JobResult::Done, None, Vec::new());
        }
        let pending = board.create(JobKind::SelectModel, Some(ModelId::new("s")));
        board.finish(first.id, JobResult::Canceled, None, Vec::new());

        let jobs = board.jobs();
        let ids: Vec<u64> = jobs.iter().map(|job| job.id.into()).collect();
        let expected: Vec<u64> = std::iter::once(34)
            .chain(3..=33)
            .chain(std::iter::once(1))
            .collect();
        assert_eq!(ids, expected);
        assert_eq!(board.get(pending.id), Some(&pending));
    }
}
