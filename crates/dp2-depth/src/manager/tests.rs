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
    ModelControl, ModelControlError, ModelId, ModelJob, ModelObserver, ModelRefreshReport,
    ModelRefreshStatus, ModelState, ModelsSnapshot, testing::FakeDepthEstimator,
};
use pretty_assertions::assert_eq;
use tokio::sync::watch;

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

/// Records every snapshot and publishes the latest one on a watch channel.
struct Recorder {
    snapshots: Mutex<Vec<ModelsSnapshot>>,
    latest: watch::Sender<ModelsSnapshot>,
}

impl Recorder {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            snapshots: Mutex::new(Vec::new()),
            latest: watch::Sender::new(ModelsSnapshot::default()),
        })
    }

    fn progress_of(&self, job: JobId) -> Vec<JobProgress> {
        let mut seen: Vec<JobProgress> = self
            .snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter_map(|s| s.jobs.iter().find(|j| j.id == job).and_then(|j| j.progress))
            .collect();
        seen.dedup();
        seen
    }

    async fn wait_for_job(&self, job: JobId, pred: impl Fn(&ModelJob) -> bool) -> ModelJob {
        let mut rx = self.latest.subscribe();
        let found = tokio::time::timeout(
            Duration::from_secs(5),
            rx.wait_for(|s| s.jobs.iter().any(|j| j.id == job && pred(j))),
        )
        .await
        .expect("timed out waiting for job state")
        .expect("recorder dropped");
        found
            .jobs
            .iter()
            .find(|j| j.id == job)
            .cloned()
            .expect("job present")
    }
}

impl ModelObserver for Recorder {
    fn on_models_changed(&self, snapshot: &ModelsSnapshot) {
        self.snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(snapshot.clone());
        self.latest.send_replace(snapshot.clone());
    }
}

struct Harness {
    manager: ModelManager<Arc<FakeSource>>,
    task: ModelManagerTask<Arc<FakeSource>>,
    loader: Arc<FakeLoader>,
    sink: Arc<SpySink>,
    recorder: Arc<Recorder>,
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
    let recorder = Recorder::new();
    manager.set_observer(recorder.clone());
    Harness {
        manager,
        task,
        loader,
        sink,
        recorder,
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

    let job = h.manager.select_model(&id)?;
    let queued = h.manager.snapshot();
    assert_eq!(
        (queued.models[0].state, queued.models[0].job_id, job.state),
        (ModelState::Remote, Some(job.id), JobState::Waiting)
    );

    h.task.run_pending().await;

    let done = h.manager.snapshot();
    assert_eq!(done.jobs, vec![finished(&job, JobResult::Done, None)]);
    assert_eq!(
        (done.models[0].state, done.models[0].job_id),
        (ModelState::Local, None)
    );
    assert_eq!(h.sink.installed(), vec![id]);
    assert_eq!(
        *h.loader
            .loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![dir.path().join("depthpro2-s.onnx")]
    );
    let progress = |received| JobProgress {
        received_bytes: received,
        total_bytes: Some(10),
    };
    assert_eq!(
        h.recorder.progress_of(job.id),
        vec![progress(0), progress(4), progress(8), progress(10)]
    );
    Ok(())
}

#[tokio::test]
async fn a_newer_selection_cancels_a_waiting_one() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);

    let first = h.manager.select_model(&ModelId::new("s"))?;
    let second = h.manager.select_model(&ModelId::new("b"))?;
    h.task.run_pending().await;

    assert_eq!(
        h.manager.snapshot().jobs,
        vec![
            finished(
                &first,
                JobResult::Canceled,
                Some("replaced by a newer model selection")
            ),
            finished(&second, JobResult::Done, None),
        ]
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
    let recorder = h.recorder.clone();
    let runner = tokio::spawn(h.task.run());

    let job = h.manager.select_model(&ModelId::new("s"))?;
    recorder
        .wait_for_job(job.id, |j| j.progress.is_some_and(|p| p.received_bytes > 0))
        .await;
    h.manager.cancel_job(job.id)?;
    let ended = recorder
        .wait_for_job(job.id, |j| j.state == JobState::Finished)
        .await;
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

    let job = h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending().await;

    let snapshot = h.manager.snapshot();
    let message = format!(
        "checksum mismatch for model 's': expected {}, got {}",
        sha256_of(b"expected"),
        sha256_of(b"tampered")
    );
    assert_eq!(
        snapshot.jobs,
        vec![finished(&job, JobResult::Failed, Some(&message))]
    );
    assert_eq!(snapshot.models[0].state, ModelState::Remote);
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

    let job = h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending().await;

    assert_eq!(
        h.manager.snapshot().jobs,
        vec![finished(
            &job,
            JobResult::Failed,
            Some("depth estimation failed: corrupt ONNX graph")
        )]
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

    let job = h.manager.refresh_models()?;
    h.task.run_pending().await;

    let refreshed = h.manager.snapshot().jobs.pop().expect("refresh job");
    assert_eq!(
        refreshed,
        ModelJob {
            refresh_results: vec![ModelRefreshReport {
                id: ModelId::new("s"),
                status: ModelRefreshStatus::UpToDate,
                message: None,
            }],
            ..finished(&job, JobResult::Done, None)
        }
    );
    assert_eq!(job.kind, JobKind::RefreshModels);
    assert_eq!(source.requests(), (2, 1));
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
            offline.manager.select_model(&ModelId::new("s")),
            offline.manager.refresh_models(),
            offline.manager.cancel_job(JobId::from(9)),
            no_cache.select_model(&ModelId::new("s")),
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
