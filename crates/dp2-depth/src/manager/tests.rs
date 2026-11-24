// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use dp2_core::{
    DepthError, DepthEstimator, EstimatorSink, JobId, JobKind, JobProgress, JobResult, JobState,
    JobSubscription, ModelControl, ModelControlError, ModelId, ModelJob, ModelRefreshReport,
    ModelRefreshStatus, ModelState, QueuedJob, testing::FakeDepthEstimator,
};
use futures_util::FutureExt;
use pretty_assertions::assert_eq;

use super::{EstimatorLoader, ModelManager, ModelManagerTask};
use crate::{
    DepthPro2Config, ModelCache, ModelCatalog, OsStagingStorage, RemoteRevision,
    fakes::{FakeSource, Remote, sha256_of, spec, staging_files},
};

#[derive(Default)]
struct FakeLoader {
    loaded: Mutex<Vec<PathBuf>>,
    fail: bool,
}

impl EstimatorLoader for FakeLoader {
    fn load(&self, config: &DepthPro2Config) -> Result<Box<dyn DepthEstimator>, DepthError> {
        if self.fail {
            return Err(DepthError::Inference("corrupt ONNX graph".into()));
        }
        self.loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(config.model_path.clone());
        Ok(Box::new(FakeDepthEstimator::constant(2.0, 500.0)))
    }
}

#[derive(Default)]
struct SpySink {
    installed: Mutex<Vec<ModelId>>,
}

impl SpySink {
    fn installed(&self) -> Vec<ModelId> {
        self.installed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl EstimatorSink for SpySink {
    fn install_estimator(&self, id: ModelId, _estimator: Box<dyn DepthEstimator>) {
        self.installed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(id);
    }
}

/// Reads every state of a job until it finishes.
async fn collect(mut updates: JobSubscription) -> Vec<ModelJob> {
    let mut seen = Vec::new();
    while let Some(job) = updates.next().await {
        seen.push(job);
    }
    seen
}

/// Waits, for at most five seconds, until the job reaches a state matching
/// `pred`, and returns that state.
async fn wait_for(updates: &mut JobSubscription, pred: impl Fn(&ModelJob) -> bool) -> ModelJob {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let job = updates.next().await.expect("job finished early");
            if pred(&job) {
                return job;
            }
        }
    })
    .await
    .expect("timed out waiting for job state")
}

fn progress_of(states: &[ModelJob]) -> Vec<JobProgress> {
    let mut seen: Vec<JobProgress> = states.iter().filter_map(|job| job.progress).collect();
    seen.dedup();
    seen
}

struct Harness {
    manager: ModelManager<Arc<FakeSource>>,
    task: ModelManagerTask<Arc<FakeSource>>,
    loader: Arc<FakeLoader>,
    sink: Arc<SpySink>,
}

fn harness(dir: &Path, source: &Arc<FakeSource>, ids: &[&str], downloads: bool) -> Harness {
    harness_with_loader(dir, source, ids, downloads, FakeLoader::default())
}

fn harness_with_loader(
    dir: &Path,
    source: &Arc<FakeSource>,
    ids: &[&str],
    downloads: bool,
    loader: FakeLoader,
) -> Harness {
    let cache = ModelCache::new(
        dir,
        ids.iter().map(|id| spec(id)).collect(),
        Arc::clone(source),
        Arc::new(OsStagingStorage),
    );
    let catalog = ModelCatalog::new().with_cached_models(
        &cache,
        &DepthPro2Config::new("unused.onnx"),
        downloads,
    );
    let loader = Arc::new(loader);
    let sink = Arc::new(SpySink::default());
    let (manager, task) = ModelManager::new(
        catalog,
        downloads.then_some(cache),
        loader.clone(),
        sink.clone(),
    );
    Harness {
        manager,
        task,
        loader,
        sink,
    }
}

fn finished(job: &ModelJob, result: JobResult, message: Option<&str>) -> ModelJob {
    ModelJob {
        state: JobState::Finished,
        result: Some(result),
        progress: None,
        message: message.map(ToOwned::to_owned),
        ..job.clone()
    }
}

#[tokio::test]
async fn selecting_a_remote_model_downloads_loads_and_installs_it()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"0123456789", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let id = ModelId::new("s");

    let QueuedJob { job, updates } = h.manager.select_model(&id)?;
    let waiting = h.manager.snapshot();
    assert_eq!(
        (waiting.models[0].state, waiting.models[0].job_id, job.state),
        (ModelState::Remote, Some(job.id), JobState::Waiting)
    );

    let ((), states) = tokio::join!(h.task.run_pending(), collect(updates));

    assert_eq!(states.last(), Some(&finished(&job, JobResult::Done, None)));
    // The subscription coalesces updates, so intermediate values depend on
    // scheduling. The first and last values and their order do not.
    let received: Vec<u64> = progress_of(&states)
        .iter()
        .map(|p| p.received_bytes)
        .collect();
    assert_eq!(
        (
            received.first(),
            received.last(),
            received.is_sorted(),
            progress_of(&states)
                .iter()
                .all(|p| p.total_bytes == Some(10)),
        ),
        (Some(&0), Some(&10), true, true)
    );
    let done = h.manager.snapshot();
    assert_eq!(
        (done.models[0].state, done.models[0].job_id, done.jobs),
        (ModelState::Local, None, Vec::new())
    );
    assert_eq!(h.sink.installed(), vec![id]);
    assert_eq!(
        *h.loader
            .loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![dir.path().join("depthpro2-s.onnx")]
    );
    Ok(())
}

#[tokio::test]
async fn progress_is_published_once_per_percent() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let h = harness(dir.path(), &source, &["s"], true);
    let QueuedJob { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;

    let published: Vec<(u64, bool)> = [0, 5, 10, 15, 19, 20, 1000]
        .into_iter()
        .map(|received| {
            h.manager.inner.report_progress(job.id, received, 1000);
            (received, updates.next().now_or_never().is_some())
        })
        .collect();

    assert_eq!(
        published,
        vec![
            (0, true),
            (5, false),
            (10, true),
            (15, false),
            (19, false),
            (20, true),
            (1000, true),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn a_newer_selection_cancels_a_waiting_one() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);

    let mut first = h.manager.select_model(&ModelId::new("s"))?;
    let mut second = h.manager.select_model(&ModelId::new("b"))?;
    h.task.run_pending().await;

    assert_eq!(
        (first.updates.next().await, second.updates.next().await),
        (
            Some(finished(
                &first.job,
                JobResult::Canceled,
                Some("replaced by a newer model selection")
            )),
            Some(finished(&second.job, JobResult::Done, None)),
        )
    );
    assert_eq!(h.sink.installed(), vec![ModelId::new("b")]);
    Ok(())
}

#[tokio::test]
async fn cancelling_a_running_download_removes_the_partial_file()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let body = b"stalled-model-bytes".to_vec();
    let source = FakeSource::new(Remote::Stalls {
        revision: RemoteRevision {
            commit: "c1".into(),
            sha256: sha256_of(&body),
            size: body.len() as u64,
        },
        body,
    });
    let h = harness(dir.path(), &source, &["s"], true);
    let runner = tokio::spawn(h.task.run());

    let QueuedJob { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    wait_for(&mut updates, |j| {
        j.progress.is_some_and(|p| p.received_bytes > 0)
    })
    .await;
    h.manager.cancel_job(job.id)?;
    let ended = wait_for(&mut updates, |j| j.state == JobState::Finished).await;
    runner.abort();

    assert_eq!(
        ended,
        finished(&job, JobResult::Canceled, Some("cancelled on request"))
    );
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
    assert_eq!(h.sink.installed(), Vec::<ModelId>::new());
    Ok(())
}

#[tokio::test]
async fn failed_download_finishes_the_job_with_the_reason() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::Serves {
        revision: RemoteRevision {
            commit: "c1".into(),
            sha256: sha256_of(b"expected"),
            size: 8,
        },
        body: b"tampered".to_vec(),
    });
    let mut h = harness(dir.path(), &source, &["s"], true);

    let QueuedJob { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending().await;

    let message = format!(
        "checksum mismatch for model 's': expected {}, got {}",
        sha256_of(b"expected"),
        sha256_of(b"tampered")
    );
    assert_eq!(
        updates.next().await,
        Some(finished(&job, JobResult::Failed, Some(&message)))
    );
    let snapshot = h.manager.snapshot();
    assert_eq!(
        (snapshot.models[0].state, snapshot.jobs),
        (ModelState::Remote, Vec::new())
    );
    Ok(())
}

#[tokio::test]
async fn failed_load_finishes_the_job_with_the_reason() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = FakeLoader {
        fail: true,
        ..FakeLoader::default()
    };
    let mut h = harness_with_loader(dir.path(), &source, &["s"], true, loader);

    let QueuedJob { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending().await;

    assert_eq!(
        updates.next().await,
        Some(finished(
            &job,
            JobResult::Failed,
            Some("depth estimation failed: corrupt ONNX graph")
        ))
    );
    assert_eq!(h.sink.installed(), Vec::<ModelId>::new());
    Ok(())
}

#[tokio::test]
async fn refresh_reports_each_cached_model() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending().await;

    let QueuedJob { job, mut updates } = h.manager.refresh_models()?;
    h.task.run_pending().await;

    assert_eq!(
        updates.next().await,
        Some(ModelJob {
            refresh_results: vec![ModelRefreshReport {
                id: ModelId::new("s"),
                status: ModelRefreshStatus::UpToDate,
                message: None,
            }],
            ..finished(&job, JobResult::Done, None)
        })
    );
    assert_eq!(
        (job.kind, source.requests()),
        (JobKind::RefreshModels, (2, 1))
    );
    Ok(())
}

#[tokio::test]
async fn rejects_requests_that_cannot_run() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let offline = harness(dir.path(), &source, &["s"], false);
    let catalog = ModelCatalog::new().with_cached_models(
        &ModelCache::new(
            dir.path(),
            vec![spec("s")],
            Arc::clone(&source),
            Arc::new(OsStagingStorage),
        ),
        &DepthPro2Config::new("unused.onnx"),
        true,
    );
    let (no_cache, _task) = ModelManager::<Arc<FakeSource>>::new(
        catalog,
        None,
        Arc::new(FakeLoader::default()),
        Arc::new(SpySink::default()),
    );

    assert_eq!(
        (
            offline.manager.snapshot().models,
            offline
                .manager
                .select_model(&ModelId::new("s"))
                .map(|q| q.job),
            offline.manager.refresh_models().map(|q| q.job),
            offline.manager.cancel_job(JobId::from(9)),
            no_cache.select_model(&ModelId::new("s")).map(|q| q.job),
        ),
        (
            Vec::new(),
            Err(ModelControlError::UnknownModel(ModelId::new("s"))),
            Err(ModelControlError::RefreshDisabled),
            Err(ModelControlError::NoSuchJob(JobId::from(9))),
            Err(ModelControlError::DownloadDisabled(ModelId::new("s"))),
        )
    );
    Ok(())
}
