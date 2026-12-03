// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
};

use assert_matches::assert_matches;
use dp2_core::{
    ActiveModel, ChangeNotifier, ChangeSubscription, DepthError, DepthEstimator, DownloadPolicy,
    EstimatorSink, ExecutionProvider, InputFrames, JobEnd, JobHandle, JobId, JobPhase, JobProgress,
    JobStage, JobSubscription, JobTarget, ModelControl, ModelControlError, ModelId, ModelJob,
    ModelJobOutcome, ModelOutcome, ModelRefreshReport, ModelRefreshStatus, ModelState, SourceStop,
    UserSettings, VideoFrame,
    testing::{FakeDepthEstimator, FakeSettingsStore},
};
use futures_util::FutureExt;
use pretty_assertions::assert_eq;
use rstest::rstest;

use super::{
    CacheFiles, CancelHandle, EstimatorLoader, LoadedEstimator, ModelManager, ModelManagerTask,
    RestartObserver, VariantSupport,
};
use crate::{
    CheckEnvironment, DepthPro2Config, ModelCache, ModelCatalog, ModelStoreError, OsStagingStorage,
    RemoteRevision, VariantCheck, VariantKind, VariantMaker, VariantOutcome, VariantSpeed,
    fakes::{FakeSource, Remote, sha256_of, spec, staging_files, test_commit},
};

const VARIANT_SPEED: VariantSpeed = VariantSpeed {
    original_median: std::time::Duration::from_millis(100),
    variant_median: std::time::Duration::from_millis(60),
};

struct FakeLoader {
    loaded: Mutex<Vec<PathBuf>>,
    /// The size of the frames that each load was configured for.
    frames: Mutex<Vec<Option<dp2_core::Dimensions>>>,
    restarts: Mutex<Vec<Arc<dyn RestartObserver>>>,
    fail: bool,
    used_released_variant: bool,
    execution_provider: ExecutionProvider,
}

impl Default for FakeLoader {
    fn default() -> Self {
        Self {
            loaded: Mutex::default(),
            frames: Mutex::default(),
            restarts: Mutex::default(),
            fail: false,
            used_released_variant: false,
            execution_provider: ExecutionProvider::Cpu,
        }
    }
}

impl FakeLoader {
    /// The restart observer of the most recent load.
    fn last_restarts(&self) -> Option<Arc<dyn RestartObserver>> {
        self.restarts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last()
            .cloned()
    }
}

impl EstimatorLoader for FakeLoader {
    fn load(
        &self,
        config: &DepthPro2Config,
        restarts: Arc<dyn RestartObserver>,
    ) -> Result<LoadedEstimator, DepthError> {
        self.restarts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(restarts);
        if self.fail {
            return Err(DepthError::Inference(dp2_core::ErrorCause::new(
                std::io::Error::other("corrupt ONNX graph"),
            )));
        }
        self.loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(config.model_path.clone());
        self.frames
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(config.frames);
        Ok(LoadedEstimator {
            estimator: Box::new(FakeDepthEstimator::constant(2.0, 500.0)),
            execution_provider: self.execution_provider,
            used_released_variant: self.used_released_variant && config.released_variant.is_some(),
        })
    }
}

#[derive(Default)]
struct SpySink {
    installed: Mutex<Vec<ActiveModel>>,
    selections: Mutex<Vec<Option<ModelId>>>,
}

impl SpySink {
    fn installed(&self) -> Vec<ModelId> {
        self.installed_models()
            .into_iter()
            .map(|model| model.id)
            .collect()
    }

    fn installed_models(&self) -> Vec<ActiveModel> {
        self.installed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn selections(&self) -> Vec<Option<ModelId>> {
        self.selections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl EstimatorSink for SpySink {
    fn install_estimator(&self, model: ActiveModel, _estimator: Box<dyn DepthEstimator>) {
        self.installed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(model);
    }

    fn set_execution_provider(&self, model: &ModelId, provider: ExecutionProvider) {
        let mut installed = self
            .installed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(last) = installed.last_mut()
            && &last.id == model
        {
            last.execution_provider = Some(provider);
        }
    }

    fn set_selected_model(&self, model: Option<ModelId>) {
        self.selections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(model);
    }
}

/// Loader that reports when a load starts and finishes it only when the test
/// releases it.
struct GatedLoader {
    started: mpsc::Sender<()>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl EstimatorLoader for GatedLoader {
    fn load(
        &self,
        _config: &DepthPro2Config,
        _restarts: Arc<dyn RestartObserver>,
    ) -> Result<LoadedEstimator, DepthError> {
        let _ = self.started.send(());
        let _ = self
            .release
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .recv();
        Ok(LoadedEstimator {
            estimator: Box::new(FakeDepthEstimator::constant(2.0, 500.0)),
            execution_provider: ExecutionProvider::Cpu,
            used_released_variant: false,
        })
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
    loop {
        let job = updates.next().await.expect("job finished early");
        if pred(&job) {
            return job;
        }
    }
}

fn progress_of(states: &[ModelJob]) -> Vec<JobProgress> {
    let mut seen: Vec<JobProgress> = states
        .iter()
        .filter_map(|job| job.phase.progress())
        .collect();
    seen.dedup();
    seen
}

struct Harness {
    manager: ModelManager<Arc<FakeSource>>,
    task: ModelManagerTask<Arc<FakeSource>>,
    loader: Arc<FakeLoader>,
    sink: Arc<SpySink>,
}

/// The policy that the `downloads` flag of the harness functions selects:
/// allowed, or locked off as by `--no-auto-download`.
fn policy(downloads: bool) -> DownloadPolicy {
    if downloads {
        DownloadPolicy::Allowed
    } else {
        DownloadPolicy::Locked
    }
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
    let loader = Arc::new(loader);
    let (manager, task, sink) = manager_with(
        dir,
        source,
        ids,
        (policy(downloads), Arc::new(FakeSettingsStore::new())),
        loader.clone(),
    );
    Harness {
        manager,
        task,
        loader,
        sink,
    }
}

fn manager_with(
    dir: &Path,
    source: &Arc<FakeSource>,
    ids: &[&str],
    downloads_and_settings: (DownloadPolicy, Arc<FakeSettingsStore>),
    loader: Arc<dyn EstimatorLoader>,
) -> (
    ModelManager<Arc<FakeSource>>,
    ModelManagerTask<Arc<FakeSource>>,
    Arc<SpySink>,
) {
    manager_with_variants(dir, source, ids, downloads_and_settings, loader, None)
}

fn manager_with_variants(
    dir: &Path,
    source: &Arc<FakeSource>,
    ids: &[&str],
    (downloads, settings): (DownloadPolicy, Arc<FakeSettingsStore>),
    loader: Arc<dyn EstimatorLoader>,
    variants: Option<VariantSupport>,
) -> (
    ModelManager<Arc<FakeSource>>,
    ModelManagerTask<Arc<FakeSource>>,
    Arc<SpySink>,
) {
    let cache = ModelCache::new(
        dir,
        ids.iter().map(|id| spec(id)).collect(),
        Arc::clone(source),
        Arc::new(OsStagingStorage),
    );
    let catalog = ModelCatalog::new(DepthPro2Config::new("unused.onnx")).with_cached_models(&cache);
    let sink = Arc::new(SpySink::default());
    let (manager, task) =
        ModelManager::new(catalog, Some(cache), downloads, settings, loader, variants);
    (manager, task, sink)
}

fn finished(job: &ModelJob, end: JobEnd) -> ModelJob {
    ModelJob {
        phase: JobPhase::Finished(end),
        ..job.clone()
    }
}

fn canceled(reason: &str) -> JobEnd {
    JobEnd::Canceled {
        reason: reason.into(),
    }
}

fn failed(message: &str) -> JobEnd {
    JobEnd::Failed {
        message: message.into(),
    }
}

#[tokio::test]
async fn selecting_a_remote_model_downloads_loads_and_installs_it()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"0123456789", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let id = ModelId::new("s");

    let JobHandle { job, updates } = h.manager.select_model(&id)?;
    let waiting = h.manager.snapshot();
    assert_eq!(
        (
            waiting.models[0].state,
            waiting.models[0].job_id,
            job.phase.clone()
        ),
        (ModelState::Remote, Some(job.id), JobPhase::Waiting)
    );

    let ((), states) = tokio::join!(h.task.run_pending(h.sink.clone()), collect(updates));

    assert_eq!(states.last(), Some(&finished(&job, JobEnd::Done)));
    // The subscription coalesces updates, so which progress values arrive
    // depends on scheduling. The job's next phase can replace even the last
    // one. The values still arrive in order and within the file's size.
    let received: Vec<u64> = progress_of(&states)
        .iter()
        .map(|p| p.received_bytes)
        .collect();
    assert_eq!(
        (
            received.is_sorted(),
            received.iter().all(|&bytes| bytes <= 10),
            progress_of(&states)
                .iter()
                .all(|p| p.total_bytes == Some(10)),
        ),
        (true, true, true)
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
    let JobHandle { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    h.manager.inner.start(job.id).expect("the job is waiting");
    updates.next().now_or_never();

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
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        (first.updates.next().await, second.updates.next().await),
        (
            Some(finished(
                &first.job,
                canceled("replaced by a newer model selection")
            )),
            Some(finished(&second.job, JobEnd::Done)),
        )
    );
    assert_eq!(h.sink.installed(), vec![ModelId::new("b")]);
    Ok(())
}

#[rstest]
#[case::cancel_job(false, "cancelled on request")]
#[case::shutdown(true, "the daemon is shutting down")]
#[tokio::test]
async fn cancelling_a_running_download_keeps_the_partial_file_for_resuming(
    #[case] stop_daemon: bool,
    #[case] reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let body = b"stalled-model-bytes".to_vec();
    let source = FakeSource::new(Remote::Stalls {
        revision: RemoteRevision {
            commit: test_commit("c1"),
            sha256: sha256_of(&body),
            size: body.len() as u64,
        },
        body,
    });
    let h = harness(dir.path(), &source, &["s"], true);
    let shutdown = SourceStop::new();
    let runner = tokio::spawn(h.task.run_until_shutdown(h.sink.clone(), shutdown.clone()));

    let JobHandle { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    wait_for(&mut updates, |j| {
        j.phase.progress().is_some_and(|p| p.received_bytes > 0)
    })
    .await;
    if stop_daemon {
        shutdown.request();
    } else {
        h.manager.cancel_job(job.id)?;
    }
    let ended = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        wait_for(&mut updates, ModelJob::is_finished),
    )
    .await?;
    shutdown.request();
    tokio::time::timeout(std::time::Duration::from_secs(5), runner).await??;

    assert_eq!(ended, finished(&job, canceled(reason)));
    assert_eq!(staging_files(dir.path()), vec![".tmp-s@c1.part".to_owned()]);
    assert_eq!(h.sink.installed(), Vec::<ModelId>::new());
    Ok(())
}

#[tokio::test]
async fn failed_download_finishes_the_job_with_the_reason() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::Serves {
        revision: RemoteRevision {
            commit: test_commit("c1"),
            sha256: sha256_of(b"expected"),
            size: 8,
        },
        body: b"tampered".to_vec(),
    });
    let mut h = harness(dir.path(), &source, &["s"], true);

    let JobHandle { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending(h.sink.clone()).await;

    let message = format!(
        "checksum mismatch for model 's': expected {}, got {}",
        sha256_of(b"expected"),
        sha256_of(b"tampered")
    );
    assert_eq!(updates.next().await, Some(finished(&job, failed(&message))));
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

    let JobHandle { job, mut updates } = h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        updates.next().await,
        Some(finished(
            &job,
            failed("depth estimation failed: corrupt ONNX graph")
        ))
    );
    assert_eq!(h.sink.installed(), Vec::<ModelId>::new());
    Ok(())
}

/// A manager over a cache in `dir` that already contains the model `s`,
/// with nothing installed, as after a restart of the daemon.
async fn harness_with_local_model(
    dir: &Path,
    loader: FakeLoader,
) -> Result<Harness, Box<dyn std::error::Error>> {
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut first = harness(dir, &source, &["s"], true);
    first.manager.download_model(&ModelId::new("s"))?;
    first.task.run_pending(first.sink.clone()).await;
    Ok(harness_with_loader(dir, &source, &["s"], true, loader))
}

#[tokio::test]
async fn a_local_model_selected_on_demand_loads_when_it_is_asked_for()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let mut h = harness_with_local_model(dir.path(), FakeLoader::default()).await?;
    let id = ModelId::new("s");

    let widescreen = dp2_core::Dimensions::new(1280, 720)?;

    let deferred = h.manager.select_model_on_demand(&id)?.is_none();
    h.task.run_pending(h.sink.clone()).await;
    let selected = (h.manager.snapshot().jobs, h.sink.installed());
    h.manager.load_selected(widescreen);
    h.manager.load_selected(widescreen);
    let loading = h.manager.snapshot().jobs.len();
    h.task.run_pending(h.sink.clone()).await;
    h.manager.load_selected(widescreen);
    let configured_for = h
        .loader
        .frames
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();

    assert_eq!(
        (
            deferred,
            selected,
            loading,
            h.sink.installed(),
            h.manager.snapshot().jobs,
            configured_for,
        ),
        (
            true,
            (Vec::new(), Vec::new()),
            1,
            vec![id],
            Vec::new(),
            vec![Some(widescreen)]
        )
    );
    Ok(())
}

#[tokio::test]
async fn a_model_that_is_not_local_is_selected_at_once() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let id = ModelId::new("s");

    let job = h.manager.select_model_on_demand(&id)?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        (job.map(|handle| handle.job.target), h.sink.installed()),
        (Some(JobTarget::SelectModel(id.clone())), vec![id])
    );
    Ok(())
}

#[tokio::test]
async fn a_failed_load_on_demand_withdraws_the_selection() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let loader = FakeLoader {
        fail: true,
        ..FakeLoader::default()
    };
    let mut h = harness_with_local_model(dir.path(), loader).await?;
    h.manager.select_model_on_demand(&ModelId::new("s"))?;

    let frames = dp2_core::Dimensions::new(640, 480)?;
    h.manager.load_selected(frames);
    h.task.run_pending(h.sink.clone()).await;
    h.manager.load_selected(frames);

    assert_eq!(
        (h.sink.selections(), h.manager.snapshot().jobs),
        (vec![None], Vec::new())
    );
    Ok(())
}

#[tokio::test]
async fn refresh_reports_each_cached_model() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending(h.sink.clone()).await;

    let JobHandle { job, mut updates } = h.manager.refresh_models()?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        updates.next().await,
        Some(ModelJob {
            refresh_results: vec![ModelRefreshReport {
                id: ModelId::new("s"),
                status: ModelRefreshStatus::UpToDate,
                message: None,
            }],
            ..finished(&job, JobEnd::Done)
        })
    );
    assert_eq!(
        (job.target, source.requests()),
        (JobTarget::RefreshModels, (2, 1))
    );
    Ok(())
}

#[tokio::test]
async fn rejects_requests_that_need_downloads_when_they_are_disabled()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let offline = harness(dir.path(), &source, &["s"], false);
    let snapshot = offline.manager.snapshot();

    assert_eq!(
        (
            snapshot.downloads,
            snapshot.models.iter().map(|m| m.state).collect::<Vec<_>>(),
            offline
                .manager
                .select_model(&ModelId::new("s"))
                .map(|q| q.job),
            offline.manager.refresh_models().map(|q| q.job),
            offline.manager.cancel_job(JobId::from(9)),
        ),
        (
            DownloadPolicy::Locked,
            vec![ModelState::Remote],
            Err(ModelControlError::DownloadDisabled(ModelId::new("s"))),
            Err(ModelControlError::RefreshDisabled),
            Err(ModelControlError::NoSuchJob(JobId::from(9))),
        )
    );
    Ok(())
}

#[tokio::test]
async fn selecting_the_active_model_changes_nothing() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let id = ModelId::new("s");
    h.manager.select_model(&id)?;
    h.task.run_pending(h.sink.clone()).await;
    let requests = source.requests();

    let JobHandle { job, mut updates } = h.manager.select_model(&id)?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        (
            job.phase,
            updates.next().await,
            h.manager.snapshot().jobs,
            h.sink.installed(),
            source.requests(),
        ),
        (
            JobPhase::Finished(JobEnd::Done),
            None,
            Vec::new(),
            vec![id],
            requests,
        )
    );
    Ok(())
}

#[tokio::test]
async fn selecting_the_model_being_switched_to_returns_its_job()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let id = ModelId::new("s");

    let first = h.manager.select_model(&id)?;
    let second = h.manager.select_model(&id)?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        (
            second.job,
            collect(first.updates)
                .await
                .last()
                .map(|job| job.phase.clone()),
            h.sink.installed(),
            source.requests(),
        ),
        (
            first.job,
            Some(JobPhase::Finished(JobEnd::Done)),
            vec![id],
            (1, 1)
        )
    );
    Ok(())
}

#[tokio::test]
async fn selecting_the_active_model_cancels_a_switch_to_another_model()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    let s = ModelId::new("s");
    h.manager.select_model(&s)?;
    h.task.run_pending(h.sink.clone()).await;

    let mut switch = h.manager.select_model(&ModelId::new("b"))?;
    let back = h.manager.select_model(&s)?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        (
            switch.updates.next().await,
            back.job.phase,
            h.sink.installed()
        ),
        (
            Some(finished(
                &switch.job,
                canceled("replaced by a newer model selection")
            )),
            JobPhase::Finished(JobEnd::Done),
            vec![s],
        )
    );
    Ok(())
}

#[tokio::test]
async fn each_model_keeps_the_outcome_of_its_most_recent_job()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::Serves {
        revision: RemoteRevision {
            commit: test_commit("c1"),
            sha256: sha256_of(b"expected"),
            size: 8,
        },
        body: b"tampered".to_vec(),
    });
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    let (s, b) = (ModelId::new("s"), ModelId::new("b"));
    let failed_job = h.manager.select_model(&s)?.job.id;
    h.task.run_pending(h.sink.clone()).await;
    let after_failure = h.manager.snapshot();

    source.set(Remote::serving(b"expected", "c1"));
    let cancelled = h.manager.select_model(&b)?.job.id;
    h.manager.select_model(&s)?;
    h.task.run_pending(h.sink.clone()).await;
    let refreshed = h.manager.refresh_models()?.job.id;
    h.task.run_pending(h.sink.clone()).await;

    let outcomes = |snapshot: dp2_core::ModelsSnapshot| -> Vec<Option<ModelJobOutcome>> {
        snapshot.models.into_iter().map(|m| m.last_job).collect()
    };
    let message = format!(
        "checksum mismatch for model 's': expected {}, got {}",
        sha256_of(b"expected"),
        sha256_of(b"tampered")
    );
    // The catalogue lists b before s.
    assert_eq!(
        (outcomes(after_failure), outcomes(h.manager.snapshot())),
        (
            vec![
                None,
                Some(ModelJobOutcome {
                    job_id: failed_job,
                    outcome: ModelOutcome::Selection(failed(&message)),
                }),
            ],
            vec![
                Some(ModelJobOutcome {
                    job_id: cancelled,
                    outcome: ModelOutcome::Selection(canceled(
                        "replaced by a newer model selection"
                    )),
                }),
                Some(ModelJobOutcome {
                    job_id: refreshed,
                    outcome: ModelOutcome::Refresh {
                        status: ModelRefreshStatus::UpToDate,
                        message: None,
                    },
                }),
            ],
        )
    );
    Ok(())
}

#[tokio::test]
async fn refreshing_the_active_model_loads_and_installs_the_new_version()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let id = ModelId::new("s");
    h.manager.select_model(&id)?;
    h.task.run_pending(h.sink.clone()).await;

    source.set(Remote::serving(b"model v2", "c2"));
    let JobHandle { mut updates, .. } = h.manager.refresh_models()?;
    h.task.run_pending(h.sink.clone()).await;

    let path = dir.path().join("depthpro2-s.onnx");
    assert_eq!(
        (
            updates.next().await.map(|job| job.refresh_results),
            h.sink.installed(),
            h.loader
                .loaded
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
            std::fs::read(&path)?,
        ),
        (
            Some(vec![ModelRefreshReport {
                id: id.clone(),
                status: ModelRefreshStatus::Updated,
                message: None,
            }]),
            vec![id.clone(), id],
            vec![path.clone(), path],
            b"model v2".to_vec(),
        )
    );
    Ok(())
}

#[tokio::test]
async fn cancelling_during_the_load_ends_the_job_after_the_load_without_installing()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let loader = Arc::new(GatedLoader {
        started: started_tx,
        release: Mutex::new(release_rx),
    });
    let (manager, task, sink) = manager_with(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::new(FakeSettingsStore::new())),
        loader,
    );
    let runner = tokio::spawn(task.run(sink.clone()));

    let JobHandle { job, mut updates } = manager.select_model(&ModelId::new("s"))?;
    tokio::task::spawn_blocking(move || started_rx.recv()).await??;
    let preparing = manager.snapshot();
    manager.cancel_job(job.id)?;
    // The test runtime has one thread, so yielding lets the manager's task
    // handle the cancel request before the check.
    tokio::task::yield_now().await;
    let finished_during_load = std::iter::from_fn(|| updates.next().now_or_never().flatten())
        .any(|update| update.is_finished());
    release_tx.send(())?;
    let ended = wait_for(&mut updates, ModelJob::is_finished).await;
    runner.abort();

    assert_eq!(
        (
            preparing.models.first().map(|model| model.state),
            preparing.jobs,
            finished_during_load,
            ended,
            sink.installed()
        ),
        (
            Some(ModelState::Local),
            vec![ModelJob {
                phase: JobPhase::Running {
                    stage: Some(JobStage::Preparing)
                },
                ..job.clone()
            }],
            false,
            finished(&job, canceled("cancelled on request")),
            Vec::new(),
        )
    );
    Ok(())
}

#[tokio::test]
async fn a_cancelled_refresh_keeps_the_results_of_the_models_it_refreshed()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    for id in ["s", "b"] {
        h.manager.select_model(&ModelId::new(id))?;
        h.task.run_pending(h.sink.clone()).await;
    }
    // The catalogue lists b before s, so b is refreshed first.
    let newer = b"newer s model".to_vec();
    source.set_for(
        "s",
        Remote::Stalls {
            revision: RemoteRevision {
                commit: test_commit("c2"),
                sha256: sha256_of(&newer),
                size: newer.len() as u64,
            },
            body: newer,
        },
    );
    let runner = tokio::spawn(h.task.run(h.sink.clone()));

    let JobHandle { job, mut updates } = h.manager.refresh_models()?;
    wait_for(&mut updates, |j| j.phase.progress().is_some()).await;
    h.manager.cancel_job(job.id)?;
    let ended = wait_for(&mut updates, ModelJob::is_finished).await;
    runner.abort();

    assert_eq!(
        ended,
        ModelJob {
            refresh_results: vec![ModelRefreshReport {
                id: ModelId::new("b"),
                status: ModelRefreshStatus::UpToDate,
                message: None,
            }],
            ..finished(&job, canceled("cancelled on request"))
        }
    );
    Ok(())
}

#[tokio::test]
async fn requesting_a_refresh_while_one_is_queued_returns_the_queued_refresh()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let h = harness(dir.path(), &source, &["s"], true);

    let first = h.manager.refresh_models()?;
    let second = h.manager.refresh_models()?;

    assert_eq!(
        (second.job, h.manager.snapshot().jobs.len()),
        (first.job, 1)
    );
    Ok(())
}

#[tokio::test]
async fn the_task_ends_when_every_handle_is_dropped() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let Harness {
        manager,
        task,
        sink,
        ..
    } = harness(dir.path(), &source, &["s"], true);
    let clone = manager.clone();

    drop(manager);
    drop(clone);

    task.run(sink).await;
    Ok(())
}

#[tokio::test]
async fn removes_a_downloaded_model_that_is_not_in_use() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    let (s, b) = (ModelId::new("s"), ModelId::new("b"));
    for id in [&s, &b] {
        h.manager.select_model(id)?;
        h.task.run_pending(h.sink.clone()).await;
    }
    let removable = |h: &Harness| -> Vec<(String, ModelState, bool)> {
        h.manager
            .snapshot()
            .models
            .into_iter()
            .map(|m| (m.id.into(), m.state, m.removable))
            .collect()
    };
    let before = removable(&h);

    let results = (
        h.manager.remove_model(&s),
        h.manager.remove_model(&s),
        h.manager.remove_model(&b),
    );

    assert_eq!(
        (
            before,
            results,
            removable(&h),
            dir.path().join("depthpro2-s.onnx").exists()
        ),
        (
            vec![
                ("b".to_owned(), ModelState::Local, false),
                ("s".to_owned(), ModelState::Local, true),
            ],
            (
                Ok(()),
                Err(ModelControlError::NotRemovable(s.clone())),
                Err(ModelControlError::ModelInUse(b.clone())),
            ),
            vec![
                ("b".to_owned(), ModelState::Local, false),
                ("s".to_owned(), ModelState::Remote, false),
            ],
            false,
        )
    );
    Ok(())
}

#[tokio::test]
async fn subscribers_wake_on_changes_but_not_on_reads() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let h = harness(dir.path(), &source, &["s"], true);
    let mut changes = h.manager.subscribe();

    let _ = h.manager.snapshot();
    let after_read = changes.changed().now_or_never();
    h.manager.select_model(&ModelId::new("s"))?;
    let after_select = changes.changed().now_or_never();

    assert_eq!((after_read, after_select), (None, Some(())));
    Ok(())
}

#[tokio::test]
async fn a_model_can_be_removed_while_another_downloads_and_a_partial_download_too()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let stalled = b"stalled model".to_vec();
    source.set_for(
        "x",
        Remote::Stalls {
            revision: RemoteRevision {
                commit: test_commit("c1"),
                sha256: sha256_of(&stalled),
                size: stalled.len() as u64,
            },
            body: stalled,
        },
    );
    let mut h = harness(dir.path(), &source, &["s", "b", "x"], true);
    for id in ["s", "b"] {
        h.manager.select_model(&ModelId::new(id))?;
        h.task.run_pending(h.sink.clone()).await;
    }
    let runner = tokio::spawn(h.task.run(h.sink.clone()));
    let JobHandle { job, mut updates } = h.manager.select_model(&ModelId::new("x"))?;
    wait_for(&mut updates, |j| j.phase.progress().is_some()).await;

    let removed_during_download = h.manager.remove_model(&ModelId::new("s"));
    h.manager.cancel_job(job.id)?;
    wait_for(&mut updates, ModelJob::is_finished).await;
    let partial_removable = h
        .manager
        .snapshot()
        .models
        .iter()
        .find(|m| m.id.as_str() == "x")
        .map(|m| (m.state, m.removable));
    let removed_partial = h.manager.remove_model(&ModelId::new("x"));
    runner.abort();

    assert_eq!(
        (
            removed_during_download,
            partial_removable,
            removed_partial,
            staging_files(dir.path()),
        ),
        (
            Ok(()),
            Some((ModelState::Remote, true)),
            Ok(()),
            Vec::<String>::new()
        )
    );
    Ok(())
}

#[tokio::test]
async fn turning_downloads_off_saves_the_choice_and_cancels_jobs_that_download()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let settings = Arc::new(FakeSettingsStore::new());
    let (manager, _task, _sink) = manager_with(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::clone(&settings)),
        Arc::new(FakeLoader::default()),
    );
    let JobHandle { job, .. } = manager.select_model(&ModelId::new("s"))?;

    manager.set_downloads_allowed(false)?;
    let off = manager.snapshot();
    let refused = manager.select_model(&ModelId::new("s")).map(|q| q.job);
    manager.set_downloads_allowed(true)?;

    assert_eq!(
        (
            off.downloads,
            off.jobs,
            off.models[0].last_job.clone(),
            refused,
            manager.snapshot().downloads,
            settings.saved(),
        ),
        (
            DownloadPolicy::Off,
            Vec::new(),
            Some(ModelJobOutcome {
                job_id: job.id,
                outcome: ModelOutcome::Selection(canceled("model downloads were turned off")),
            }),
            Err(ModelControlError::DownloadDisabled(ModelId::new("s"))),
            DownloadPolicy::Allowed,
            vec![
                UserSettings {
                    downloads_allowed: false
                },
                UserSettings {
                    downloads_allowed: true
                },
            ],
        )
    );
    assert_eq!(job.phase, JobPhase::Waiting);
    Ok(())
}

#[rstest::rstest]
#[case::locked_cannot_be_turned_on(
    DownloadPolicy::Locked,
    FakeSettingsStore::new(),
    true,
    Err(ModelControlError::DownloadsLocked)
)]
#[case::locked_stays_off(DownloadPolicy::Locked, FakeSettingsStore::new(), false, Ok(()))]
#[tokio::test]
async fn a_downloads_change_that_cannot_happen_leaves_the_policy_unchanged(
    #[case] start: DownloadPolicy,
    #[case] settings: FakeSettingsStore,
    #[case] allowed: bool,
    #[case] expected: Result<(), ModelControlError>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let settings = Arc::new(settings);
    let (manager, _task, _sink) = manager_with(
        dir.path(),
        &source,
        &["s"],
        (start, Arc::clone(&settings)),
        Arc::new(FakeLoader::default()),
    );

    let result = manager.set_downloads_allowed(allowed);

    assert_eq!(
        (result, manager.snapshot().downloads, settings.saved()),
        (expected, start, Vec::new())
    );
    Ok(())
}

#[tokio::test]
async fn an_unsaved_downloads_change_is_not_applied() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let settings = Arc::new(FakeSettingsStore::failing());
    let (manager, _task, _sink) = manager_with(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::clone(&settings)),
        Arc::new(FakeLoader::default()),
    );

    let result = manager.set_downloads_allowed(false);

    assert_eq!(
        (result, manager.snapshot().downloads, settings.saved()),
        (
            Err(ModelControlError::SettingsNotSaved(
                settings.failure().ok_or("the store fails")?
            )),
            DownloadPolicy::Allowed,
            Vec::new()
        )
    );
    Ok(())
}

#[rstest]
#[case::nothing(CacheFiles::None, (ModelState::Remote, false))]
#[case::partial(CacheFiles::Partial, (ModelState::Remote, true))]
#[case::complete(CacheFiles::Complete, (ModelState::Local, true))]
#[case::complete_with_partial(CacheFiles::CompleteWithPartial, (ModelState::Local, true))]
fn cache_files_give_the_state_and_whether_they_can_be_removed(
    #[case] files: CacheFiles,
    #[case] expected: (ModelState, bool),
) {
    assert_eq!((files.state(), files.removable()), expected);
}

#[test]
fn cache_files_follow_downloads_and_partial_files() {
    let steps = [
        CacheFiles::None.with_partial(true),
        CacheFiles::Partial.with_complete(true),
        CacheFiles::Complete.with_partial(true),
        CacheFiles::CompleteWithPartial.with_partial(false),
        CacheFiles::Partial.with_partial(false),
    ];

    assert_eq!(
        steps,
        [
            CacheFiles::Partial,
            CacheFiles::CompleteWithPartial,
            CacheFiles::CompleteWithPartial,
            CacheFiles::Complete,
            CacheFiles::None,
        ]
    );
}

#[tokio::test]
async fn a_failed_removal_keeps_the_cache_error_as_its_cause()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    // A partial download makes the model removable, and a directory where the
    // model file belongs makes removing the file fail.
    std::fs::create_dir(dir.path().join("depthpro2-s.onnx"))?;
    std::fs::write(dir.path().join(".tmp-s@c1.part"), b"part")?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let h = harness(dir.path(), &source, &["s"], true);

    let removed = h.manager.remove_model(&ModelId::new("s"));

    assert_matches!(
        removed,
        Err(ModelControlError::RemoveFailed { id, source })
            if id == ModelId::new("s")
                && matches!(source.downcast_ref::<ModelStoreError>(), Some(ModelStoreError::Io { .. }))
    );
    Ok(())
}

#[tokio::test]
async fn downloading_a_model_keeps_the_active_model() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s", "b"], true);
    let (s, b) = (ModelId::new("s"), ModelId::new("b"));
    h.manager.select_model(&s)?;
    h.task.run_pending(h.sink.clone()).await;

    let JobHandle { job, updates } = h.manager.download_model(&b)?;
    let ((), states) = tokio::join!(h.task.run_pending(h.sink.clone()), collect(updates));

    let local: Vec<(String, ModelState)> = h
        .manager
        .snapshot()
        .models
        .into_iter()
        .map(|model| (model.id.into(), model.state))
        .collect();
    assert_eq!(
        (
            job.target,
            states.last().map(|job| job.phase.clone()),
            local,
            h.sink.installed()
        ),
        (
            JobTarget::DownloadModel(b),
            Some(JobPhase::Finished(JobEnd::Done)),
            vec![
                ("b".to_owned(), ModelState::Local),
                ("s".to_owned(), ModelState::Local)
            ],
            vec![s]
        )
    );
    Ok(())
}

#[tokio::test]
async fn the_first_download_selects_the_model_without_loading_it()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let mut h = harness(dir.path(), &source, &["s"], true);
    let s = ModelId::new("s");

    let JobHandle { mut updates, .. } = h.manager.download_model(&s)?;
    h.task.run_pending(h.sink.clone()).await;
    let downloaded = wait_for(&mut updates, ModelJob::is_finished).await;
    let before_depth = (h.sink.selections(), h.sink.installed());

    h.manager
        .load_selected(dp2_core::Dimensions::new(1280, 720)?);
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        (downloaded.phase, before_depth, h.sink.installed()),
        (
            JobPhase::Finished(JobEnd::Done),
            (vec![Some(s.clone())], Vec::new()),
            vec![s]
        )
    );
    Ok(())
}

#[tokio::test]
async fn a_download_is_refused_while_downloads_are_off() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let h = harness(dir.path(), &source, &["s"], false);
    let s = ModelId::new("s");

    assert_eq!(
        h.manager.download_model(&s).map(|handle| handle.job),
        Err(ModelControlError::DownloadDisabled(s))
    );
    Ok(())
}

#[tokio::test]
async fn the_installed_model_reports_the_loaders_execution_provider()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = FakeLoader {
        execution_provider: ExecutionProvider::Migraphx,
        ..FakeLoader::default()
    };
    let mut h = harness_with_loader(dir.path(), &source, &["s"], true, loader);

    h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending(h.sink.clone()).await;

    assert_eq!(
        h.sink.installed_models(),
        vec![ActiveModel {
            id: ModelId::new("s"),
            execution_provider: Some(ExecutionProvider::Migraphx),
        }]
    );
    Ok(())
}

/// How a restart of the installed model's process ends: the new process
/// loads the model on the CPU, or another model replaces the estimator first.
#[rstest]
#[case::the_new_process_loads_the_model(true, JobEnd::Done, ExecutionProvider::Cpu)]
#[case::another_model_replaces_it(
    false,
    canceled("the model was replaced"),
    ExecutionProvider::Migraphx
)]
#[tokio::test]
async fn a_restart_of_the_installed_model_is_a_job(
    #[case] restarted: bool,
    #[case] end: JobEnd,
    #[case] execution_provider: ExecutionProvider,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = FakeLoader {
        execution_provider: ExecutionProvider::Migraphx,
        ..FakeLoader::default()
    };
    let mut h = harness_with_loader(dir.path(), &source, &["s"], true, loader);
    h.manager.select_model(&ModelId::new("s"))?;
    h.task.run_pending(h.sink.clone()).await;
    let restarts = h.loader.last_restarts().ok_or("the loader saw no load")?;

    restarts.restarting();
    restarts.restarting();
    let running = h.manager.snapshot().jobs;
    let job = running.first().ok_or("no restart job is running")?.clone();
    let JobHandle { updates, .. } = h.manager.watch_job(job.id)?;
    if restarted {
        restarts.restarted(ExecutionProvider::Cpu);
    } else {
        restarts.closed();
    }
    let states = collect(updates).await;

    assert_eq!(
        (
            running,
            states.last().cloned(),
            h.manager.snapshot().jobs,
            h.sink.installed_models()
        ),
        (
            vec![ModelJob {
                id: job.id,
                target: JobTarget::RestartModel(ModelId::new("s")),
                phase: JobPhase::Running {
                    stage: Some(JobStage::Preparing)
                },
                refresh_results: Vec::new(),
            }],
            Some(finished(&job, end)),
            Vec::new(),
            vec![ActiveModel {
                id: ModelId::new("s"),
                execution_provider: Some(execution_provider),
            }],
        )
    );
    Ok(())
}

/// A [`VariantMaker`] that writes a placeholder variant and gives a fixed
/// outcome.
struct FakeVariantMaker {
    outcome: VariantOutcome,
    made: Mutex<usize>,
}

impl VariantMaker for FakeVariantMaker {
    fn make(
        &self,
        _config: &DepthPro2Config,
        _kind: VariantKind,
        frames: &[Arc<VideoFrame>],
        output: &Path,
    ) -> Result<VariantOutcome, DepthError> {
        assert_eq!(frames.len(), 1, "the manager passes the latest frame");
        *self
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
        std::fs::write(output, b"variant")
            .map_err(|err| DepthError::Inference(dp2_core::ErrorCause::new(err)))?;
        Ok(self.outcome.clone())
    }

    fn environment(&self, _config: &DepthPro2Config) -> CheckEnvironment {
        CheckEnvironment("fake".to_owned())
    }
}

struct GatedVariantMaker {
    started: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    shutdown: SourceStop,
}

impl VariantMaker for GatedVariantMaker {
    fn make(
        &self,
        _config: &DepthPro2Config,
        _kind: VariantKind,
        _frames: &[Arc<VideoFrame>],
        output: &Path,
    ) -> Result<VariantOutcome, DepthError> {
        std::fs::write(output, b"incomplete variant")
            .map_err(|err| DepthError::Inference(dp2_core::ErrorCause::new(err)))?;
        let (wake, requested) = mpsc::channel();
        let _registration = self.shutdown.register(move || {
            let _ = wake.send(());
        });
        if let Some(started) = self.started.lock().expect("variant gate").take() {
            let _ = started.send(());
        }
        requested
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|err| DepthError::Inference(dp2_core::ErrorCause::new(err)))?;
        Err(DepthError::EstimatorStopped)
    }

    fn environment(&self, _config: &DepthPro2Config) -> CheckEnvironment {
        CheckEnvironment("fake".to_owned())
    }
}

#[tokio::test]
async fn shutdown_removes_an_incomplete_variant_and_finishes_the_job()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = Arc::new(FakeLoader {
        execution_provider: ExecutionProvider::Migraphx,
        ..FakeLoader::default()
    });
    let shutdown = SourceStop::new();
    let (started, converting) = tokio::sync::oneshot::channel();
    let (manager, task, sink) = manager_with_variants(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::new(FakeSettingsStore::new())),
        loader,
        Some(VariantSupport {
            allow_conversion: true,
            maker: Arc::new(GatedVariantMaker {
                started: Mutex::new(Some(started)),
                shutdown: shutdown.clone(),
            }),
            frames: Arc::new(OneFrame(Arc::new(a_frame()?))),
        }),
    );

    let runner = tokio::spawn(task.run_until_shutdown(sink.clone(), shutdown.clone()));
    let id = ModelId::new("s");
    manager.select_model(&id)?;
    let (job, ended) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        converting.await?;
        let jobs = manager.snapshot().jobs;
        let variant = jobs
            .iter()
            .find(|job| job.target == JobTarget::MakeVariant(id.clone()))
            .ok_or("no variant job is running")?;
        let mut watched = manager.watch_job(variant.id)?.updates;
        shutdown.request();
        runner.await?;
        let ended = wait_for(&mut watched, ModelJob::is_finished).await;
        Ok::<_, Box<dyn std::error::Error>>((variant.clone(), ended))
    })
    .await??;

    assert_eq!(
        (ended, staging_files(dir.path()), sink.installed()),
        (
            finished(&job, canceled("the daemon is shutting down")),
            Vec::new(),
            vec![id]
        )
    );
    Ok(())
}

/// [`InputFrames`] with one frame.
struct OneFrame(Arc<VideoFrame>);

impl InputFrames for OneFrame {
    fn latest_input(&self) -> Option<Arc<VideoFrame>> {
        Some(Arc::clone(&self.0))
    }

    fn input_changes(&self) -> ChangeSubscription {
        ChangeNotifier::new().subscribe()
    }
}

/// [`InputFrames`] for an input that has no frame until the test delivers
/// one.
#[derive(Default)]
struct LateFrames {
    frame: Mutex<Option<Arc<VideoFrame>>>,
    changes: ChangeNotifier,
}

impl LateFrames {
    fn deliver(&self, frame: VideoFrame) {
        *self
            .frame
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::new(frame));
        self.changes.notify();
    }
}

impl InputFrames for LateFrames {
    fn latest_input(&self) -> Option<Arc<VideoFrame>> {
        self.frame
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn input_changes(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }
}

/// A [`VariantMaker`] that fails its first attempt and then passes.
struct FailsOnce {
    attempts: Mutex<usize>,
}

impl VariantMaker for FailsOnce {
    fn make(
        &self,
        _config: &DepthPro2Config,
        _kind: VariantKind,
        _frames: &[Arc<VideoFrame>],
        output: &Path,
    ) -> Result<VariantOutcome, DepthError> {
        let mut attempts = self
            .attempts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *attempts += 1;
        if *attempts == 1 {
            return Err(DepthError::NoModelLoaded);
        }
        std::fs::write(output, b"variant")
            .map_err(|err| DepthError::Inference(dp2_core::ErrorCause::new(err)))?;
        Ok(VariantOutcome::Passed {
            single_precision: Vec::new(),
            speed: VARIANT_SPEED,
        })
    }

    fn environment(&self, _config: &DepthPro2Config) -> CheckEnvironment {
        CheckEnvironment("fake".to_owned())
    }
}

#[tokio::test]
async fn selecting_the_active_model_again_retries_a_variant_that_failed()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = Arc::new(FakeLoader {
        execution_provider: ExecutionProvider::Migraphx,
        ..FakeLoader::default()
    });
    let maker = Arc::new(FailsOnce {
        attempts: Mutex::new(0),
    });
    let (manager, mut task, sink) = manager_with_variants(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::new(FakeSettingsStore::new())),
        loader.clone(),
        Some(VariantSupport {
            allow_conversion: true,
            maker: maker.clone(),
            frames: Arc::new(OneFrame(Arc::new(a_frame()?))),
        }),
    );
    let id = ModelId::new("s");
    let files = || {
        loader
            .loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    };

    manager.select_model(&id)?;
    task.run_pending(sink.clone()).await;
    let after_the_failure = files();
    manager.select_model(&id)?;
    task.run_pending(sink.clone()).await;
    let after_the_retry = files();
    manager.select_model(&id)?;
    task.run_pending(sink.clone()).await;

    let model = dir.path().join("depthpro2-s.onnx");
    let variant = dir.path().join("depthpro2-s.fp16.migraphx.onnx");
    assert_eq!(
        (after_the_failure, after_the_retry, files()),
        (
            vec![model.clone()],
            vec![model.clone(), variant.clone()],
            vec![model, variant],
        )
    );
    Ok(())
}

#[tokio::test]
async fn refreshing_the_active_model_makes_its_variant_again()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = Arc::new(FakeLoader {
        execution_provider: ExecutionProvider::Migraphx,
        ..FakeLoader::default()
    });
    let maker = Arc::new(FakeVariantMaker {
        outcome: VariantOutcome::Passed {
            single_precision: Vec::new(),
            speed: VARIANT_SPEED,
        },
        made: Mutex::new(0),
    });
    let (manager, mut task, sink) = manager_with_variants(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::new(FakeSettingsStore::new())),
        loader.clone(),
        Some(VariantSupport {
            allow_conversion: true,
            maker: maker.clone(),
            frames: Arc::new(OneFrame(Arc::new(a_frame()?))),
        }),
    );
    manager.select_model(&ModelId::new("s"))?;
    task.run_pending(sink.clone()).await;

    source.set(Remote::serving(b"model v2", "c2"));
    manager.refresh_models()?;
    task.run_pending(sink.clone()).await;

    let model = dir.path().join("depthpro2-s.onnx");
    let variant = dir.path().join("depthpro2-s.fp16.migraphx.onnx");
    assert_eq!(
        (
            loader
                .loaded
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
            *maker
                .made
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        (vec![model.clone(), variant.clone(), model, variant], 2)
    );
    Ok(())
}

#[tokio::test]
async fn a_variant_is_made_when_the_input_delivers_its_first_frame()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = Arc::new(FakeLoader {
        execution_provider: ExecutionProvider::Migraphx,
        ..FakeLoader::default()
    });
    let maker = Arc::new(FakeVariantMaker {
        outcome: VariantOutcome::Passed {
            single_precision: Vec::new(),
            speed: VARIANT_SPEED,
        },
        made: Mutex::new(0),
    });
    let frames = Arc::new(LateFrames::default());
    let (manager, task, sink) = manager_with_variants(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::new(FakeSettingsStore::new())),
        loader.clone(),
        Some(VariantSupport {
            allow_conversion: true,
            maker: maker.clone(),
            frames: frames.clone(),
        }),
    );
    let runner = tokio::spawn(task.run(sink.clone()));
    let id = ModelId::new("s");
    let made = || {
        *maker
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };

    let mut changes = manager.subscribe();
    manager.select_model(&id)?;
    let made_without_a_frame = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !manager.snapshot().jobs.is_empty() {
            changes.changed().await;
        }
        made()
    })
    .await?;
    frames.deliver(a_frame()?);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while made() == 0 || !manager.snapshot().jobs.is_empty() {
            changes.changed().await;
        }
    })
    .await?;
    runner.abort();

    let files: Vec<PathBuf> = ["depthpro2-s.onnx", "depthpro2-s.fp16.migraphx.onnx"]
        .iter()
        .map(|name| dir.path().join(name))
        .collect();
    assert_eq!(
        (
            made_without_a_frame,
            made(),
            loader
                .loaded
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
        ),
        (0, 1, files)
    );
    Ok(())
}

fn a_frame() -> Result<VideoFrame, Box<dyn std::error::Error>> {
    Ok(VideoFrame::packed(
        dp2_core::Dimensions::new(1, 1)?,
        dp2_core::PixelFormat::Rgb8,
        0,
        0,
        vec![1, 2, 3],
    )?)
}

#[rstest]
#[case::the_released_graph_loaded(true, 0)]
#[case::the_original_graph_loaded(false, 1)]
#[tokio::test]
async fn the_loader_decides_whether_local_conversion_is_needed(
    #[case] used_released_variant: bool,
    #[case] conversions: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let released = dir.path().join("released");
    std::fs::create_dir(&released)?;
    std::fs::write(released.join("depthpro2-s-stream4.onnx"), b"released")?;
    let model = ModelId::new("s-stream4");
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let cache = ModelCache::new(
        dir.path(),
        vec![crate::KnownModelSpec {
            pinned: Some(RemoteRevision {
                commit: test_commit("c1"),
                sha256: sha256_of(b"model"),
                size: 5,
            }),
            ..spec(model.as_str())
        }],
        source,
        Arc::new(OsStagingStorage),
    );
    cache.ensure_model(&model, &|_, _| {}).await?;
    let catalog = ModelCatalog::new(DepthPro2Config::new("unused.onnx"))
        .with_cached_models(&cache)
        .with_migraphx_fp16_directory(released);
    assert!(catalog.released_variant(&model, &cache).is_some());
    let maker = Arc::new(FakeVariantMaker {
        outcome: VariantOutcome::Passed {
            single_precision: Vec::new(),
            speed: VARIANT_SPEED,
        },
        made: Mutex::new(0),
    });

    let (manager, mut task) = ModelManager::new(
        catalog,
        Some(cache),
        DownloadPolicy::Allowed,
        Arc::new(FakeSettingsStore::new()),
        Arc::new(FakeLoader {
            used_released_variant,
            execution_provider: ExecutionProvider::Migraphx,
            ..FakeLoader::default()
        }),
        Some(VariantSupport {
            allow_conversion: true,
            maker: maker.clone(),
            frames: Arc::new(OneFrame(Arc::new(a_frame()?))),
        }),
    );
    manager.select_model(&model)?;
    task.run_pending(Arc::new(SpySink::default())).await;
    assert_eq!(
        *maker.made.lock().expect("variant maker state"),
        conversions
    );
    Ok(())
}

/// What happens after a model loads on `provider` when the variant maker
/// gives `outcome`: which files the loader loads, how often the maker runs,
/// and whether the cache then has a variant for the provider.
#[rstest]
#[case::reuse_policy_does_not_convert(
    false,
    ExecutionProvider::Migraphx,
    VariantOutcome::Passed { single_precision: Vec::new(), speed: VARIANT_SPEED },
    &["depthpro2-s.onnx"],
    0,
    false
)]
#[case::a_cpu_provider_makes_no_variant(
    true,
    ExecutionProvider::Cpu,
    VariantOutcome::Passed { single_precision: Vec::new(), speed: VARIANT_SPEED },
    &["depthpro2-s.onnx"],
    0,
    false
)]
#[case::a_passing_variant_replaces_the_model(
    true,
    ExecutionProvider::Migraphx,
    VariantOutcome::Passed {
        single_precision: vec!["node_MatMul_250".to_owned()],
        speed: VARIANT_SPEED,
    },
    &["depthpro2-s.onnx", "depthpro2-s.fp16.migraphx.onnx"],
    1,
    true
)]
#[case::a_rejected_variant_keeps_the_model(
    true,
    ExecutionProvider::Migraphx,
    VariantOutcome::Rejected(VariantCheck::NonFinite { pixels: 3 }),
    &["depthpro2-s.onnx"],
    1,
    false
)]
#[tokio::test]
async fn a_backend_that_uses_variants_gets_one_made(
    #[case] allow_conversion: bool,
    #[case] provider: ExecutionProvider,
    #[case] outcome: VariantOutcome,
    #[case] loaded: &[&str],
    #[case] made: usize,
    #[case] cached: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let loader = Arc::new(FakeLoader {
        execution_provider: provider,
        ..FakeLoader::default()
    });
    let maker = Arc::new(FakeVariantMaker {
        outcome,
        made: Mutex::new(0),
    });
    let (manager, mut task, sink) = manager_with_variants(
        dir.path(),
        &source,
        &["s"],
        (DownloadPolicy::Allowed, Arc::new(FakeSettingsStore::new())),
        loader.clone(),
        Some(VariantSupport {
            allow_conversion,
            maker: maker.clone(),
            frames: Arc::new(OneFrame(Arc::new(a_frame()?))),
        }),
    );
    let id = ModelId::new("s");

    manager.select_model(&id)?;
    task.run_pending(sink.clone()).await;

    if made > 0 && !cached {
        let sink: Arc<dyn EstimatorSink> = sink;
        let after_reselection = manager
            .inner
            .make_variant(JobId::from(1), &id, &CancelHandle::default(), &sink)
            .await;
        assert_eq!(after_reselection, JobEnd::Done);
    }

    let cache = ModelCache::new(
        dir.path(),
        vec![spec("s")],
        Arc::clone(&source),
        Arc::new(OsStagingStorage),
    );
    let files: Vec<PathBuf> = loaded.iter().map(|name| dir.path().join(name)).collect();
    assert_eq!(
        (
            loader
                .loaded
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
            *maker
                .made
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            cache
                .variant(
                    &id,
                    VariantKind::HalfPrecision,
                    provider,
                    &CheckEnvironment("fake".to_owned())
                )
                .is_some(),
            staging_files(dir.path()),
            manager.snapshot().jobs,
        ),
        (files, made, cached, Vec::<String>::new(), Vec::new())
    );
    Ok(())
}
