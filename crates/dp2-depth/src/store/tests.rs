// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fs,
    io::{self, Write},
    path::Path,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::{Duration, SystemTime},
};

use assert_matches::assert_matches;
use dp2_core::{ExecutionProvider, ModelId};
use pretty_assertions::assert_eq;
use rstest::rstest;
use tokio::io::AsyncWrite;

use super::{
    KnownModelSpec, ModelCache, ModelStoreError, OsStagingStorage, PartialFile, RefreshOutcome,
    StagingFile, StagingStorage, is_disk_full_error,
};
use crate::{
    CheckEnvironment, RemoteRevision, StagingMode, VariantCheck, VariantKind,
    fakes::{FakeSource, Remote, sha256_of, spec, staging_files, test_commit},
};

/// Staging storage whose files accept `limit` bytes and then fail with
/// `ENOSPC`, on a filesystem that reports `free` bytes available.
struct EnospcAfterBytes {
    limit: Mutex<Option<usize>>,
    free: u64,
}

impl EnospcAfterBytes {
    fn new(limit: Option<usize>) -> Arc<Self> {
        Arc::new(Self {
            limit: Mutex::new(limit),
            free: u64::MAX,
        })
    }

    fn with_free_space(free: u64) -> Arc<Self> {
        Arc::new(Self {
            limit: Mutex::new(None),
            free,
        })
    }

    fn set_limit(&self, limit: Option<usize>) {
        *self
            .limit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = limit;
    }
}

struct LimitedFile {
    file: fs::File,
    remaining: Option<usize>,
}

impl AsyncWrite for LimitedFile {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let allowed = self.remaining.map_or(buf.len(), |rem| buf.len().min(rem));
        if allowed == 0 {
            return Poll::Ready(Err(io::Error::from(io::ErrorKind::StorageFull)));
        }
        let written = self.file.write(&buf[..allowed])?;
        if let Some(rem) = self.remaining.as_mut() {
            *rem -= written;
        }
        Poll::Ready(Ok(written))
    }

    fn poll_flush(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(self.file.flush())
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.poll_flush(cx)
    }
}

impl StagingFile for LimitedFile {
    fn finish(&mut self) -> Pin<Box<dyn std::future::Future<Output = io::Result<()>> + Send + '_>> {
        let result = self.file.flush().and_then(|()| self.file.sync_all());
        Box::pin(std::future::ready(result))
    }
}

impl StagingStorage for EnospcAfterBytes {
    fn open_staging(&self, path: &Path, mode: StagingMode) -> io::Result<Box<dyn StagingFile>> {
        let append = mode == StagingMode::Resume;
        let remaining = *self
            .limit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let file = fs::File::options()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(path)?;
        Ok(Box::new(LimitedFile { file, remaining }))
    }

    fn available_space(&self, _dir: &Path) -> io::Result<u64> {
        Ok(self.free)
    }
}

fn cache_with(
    dir: &Path,
    source: &Arc<FakeSource>,
    storage: Arc<dyn StagingStorage>,
) -> ModelCache<Arc<FakeSource>> {
    ModelCache::new(dir, vec![spec("s")], Arc::clone(source), storage)
}

fn no_progress(_received: u64, _total: u64) {}

#[rstest]
#[case::storage_full(io::Error::from(io::ErrorKind::StorageFull), true)]
#[case::quota_exceeded(io::Error::from(io::ErrorKind::QuotaExceeded), true)]
#[case::enospc(io::Error::from_raw_os_error(28), true)]
#[case::not_found(io::Error::from(io::ErrorKind::NotFound), false)]
#[cfg_attr(
    target_os = "linux",
    case::esrmnt(io::Error::from_raw_os_error(69), false)
)]
fn classifies_disk_full_errors(#[case] err: io::Error, #[case] expected: bool) {
    assert_eq!(is_disk_full_error(&err), expected);
}

#[tokio::test]
async fn refresh_downloads_only_when_the_remote_hash_changes()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model-v1-bytes", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");

    let path = cache.ensure_model(&id, &no_progress).await?;
    assert_eq!(fs::read(&path)?, b"model-v1-bytes");

    let unchanged = cache.refresh_model(&id, &no_progress).await?;
    assert_eq!(unchanged, RefreshOutcome::UpToDate { path: path.clone() });
    assert_eq!(source.requests(), (2, 1));

    source.set(Remote::serving(b"model-v2-upgraded", "c2"));
    let updated = cache.refresh_model(&id, &no_progress).await?;
    assert_eq!(
        updated,
        RefreshOutcome::Updated {
            path: path.clone(),
            sha256: sha256_of(b"model-v2-upgraded"),
        }
    );
    assert_eq!(fs::read(&path)?, b"model-v2-upgraded");
    assert_eq!(source.requests(), (3, 2));
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
    Ok(())
}

#[tokio::test]
async fn hand_copied_file_is_hashed_instead_of_downloaded() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("depthpro2-s.onnx"), b"copied-model")?;
    let source = FakeSource::new(Remote::serving(b"copied-model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    let outcome = cache
        .refresh_model(&ModelId::new("s"), &no_progress)
        .await?;

    assert_eq!(
        outcome,
        RefreshOutcome::UpToDate {
            path: dir.path().join("depthpro2-s.onnx"),
        }
    );
    assert_eq!(source.requests(), (1, 0));
    Ok(())
}

#[tokio::test]
async fn reports_download_progress() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"0123456789", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let seen = Mutex::new(Vec::new());

    cache
        .ensure_model(&ModelId::new("s"), &|received, total| {
            seen.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((received, total));
        })
        .await?;

    let seen = seen
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(seen, vec![(0, 10), (4, 10), (8, 10), (10, 10)]);
    Ok(())
}

/// A remote whose body does not match its reported revision.
fn corrupt_remote(kind: &str) -> Remote {
    let good = b"good-model-v2";
    let revision = RemoteRevision {
        commit: test_commit("c2"),
        sha256: sha256_of(good),
        size: good.len() as u64,
    };
    let body = match kind {
        "checksum" => b"evil-model-v2".to_vec(),
        "truncated" => good[..8].to_vec(),
        "oversized" => b"good-model-v2-and-more".to_vec(),
        other => panic!("unknown corruption {other}"),
    };
    Remote::Serves { revision, body }
}

/// A truncated body is kept so the next attempt resumes it. A body with wrong
/// bytes is removed.
#[rstest]
#[case::checksum("checksum", &[][..])]
#[case::truncated("truncated", &[".tmp-s@c2.part"][..])]
#[case::oversized("oversized", &[][..])]
#[tokio::test]
async fn rejects_corrupt_initial_download(
    #[case] kind: &str,
    #[case] kept: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(corrupt_remote(kind));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    let err = cache
        .ensure_model(&ModelId::new("s"), &no_progress)
        .await
        .expect_err("corrupt download must be rejected");

    assert_matches!(
        err,
        ModelStoreError::ChecksumMismatch { .. } | ModelStoreError::SizeMismatch { .. }
    );
    assert_eq!(cache.cached_path(&ModelId::new("s")), None);
    assert_eq!(staging_files(dir.path()), kept);
    Ok(())
}

#[rstest]
#[case::checksum("checksum", &[][..])]
#[case::truncated("truncated", &[".tmp-s@c2.part"][..])]
#[case::offline("offline", &[][..])]
#[tokio::test]
async fn failed_refresh_keeps_cached_model(
    #[case] kind: &str,
    #[case] kept: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"good-model-v1", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    let path = cache.ensure_model(&id, &no_progress).await?;

    source.set(if kind == "offline" {
        Remote::Offline
    } else {
        corrupt_remote(kind)
    });
    let outcome = cache.refresh_model(&id, &no_progress).await?;

    assert_matches!(outcome, RefreshOutcome::FallbackToCached { path: ref p, .. } if p == &path);
    assert_eq!(fs::read(&path)?, b"good-model-v1");
    assert_eq!(staging_files(dir.path()), kept);
    Ok(())
}

#[tokio::test]
async fn enospc_during_refresh_keeps_cached_model() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"good-model-v1", "c1"));
    let storage = EnospcAfterBytes::new(None);
    let cache = cache_with(dir.path(), &source, storage.clone());
    let id = ModelId::new("s");
    let path = cache.ensure_model(&id, &no_progress).await?;

    storage.set_limit(Some(5));
    source.set(Remote::serving(b"new-model-v2-much-larger", "c2"));
    let outcome = cache.refresh_model(&id, &no_progress).await?;

    assert_matches!(
        outcome,
        RefreshOutcome::FallbackToCached { ref warning, .. }
            if warning.contains("insufficient disk space")
    );
    assert_eq!(fs::read(&path)?, b"good-model-v1");
    assert_eq!(staging_files(dir.path()), vec![".tmp-s@c2.part".to_owned()]);
    Ok(())
}

#[tokio::test]
async fn enospc_on_initial_download_reports_the_staging_path()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"initial-model-payload", "c1"));
    let cache = cache_with(dir.path(), &source, EnospcAfterBytes::new(Some(4)));

    let err = cache
        .ensure_model(&ModelId::new("s"), &no_progress)
        .await
        .expect_err("initial download must fail on ENOSPC");

    assert_matches!(
        err,
        ModelStoreError::DiskFull { ref path, .. }
            if path.parent() == Some(dir.path())
                && path.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".part"))
    );
    assert_eq!(staging_files(dir.path()), vec![".tmp-s@c1.part".to_owned()]);
    Ok(())
}

fn revision_of(body: &[u8], commit: &str) -> RemoteRevision {
    RemoteRevision {
        commit: test_commit(commit),
        sha256: sha256_of(body),
        size: body.len() as u64,
    }
}

#[tokio::test]
async fn a_cancelled_download_resumes_from_its_partial_file()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let body = b"stalled-model-bytes".to_vec();
    let source = FakeSource::new(Remote::Stalls {
        revision: revision_of(&body, "c1"),
        body: body.clone(),
    });
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");

    let cancelled = tokio::select! {
        result = cache.ensure_model(&id, &no_progress) => Some(result),
        () = source.stalled() => None,
    };
    let partial = staging_files(dir.path());
    source.set(Remote::Serves {
        revision: revision_of(&body, "c1"),
        body: body.clone(),
    });
    let path = cache.ensure_model(&id, &no_progress).await?;

    assert_matches!(cancelled, None);
    assert_eq!(
        (
            partial,
            source.fetch_offsets(),
            fs::read(&path)?,
            staging_files(dir.path())
        ),
        (
            vec![".tmp-s@c1.part".to_owned()],
            vec![0, 4],
            body,
            Vec::new()
        )
    );
    Ok(())
}

#[tokio::test]
async fn restarts_the_download_when_the_server_ignores_the_range()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(".tmp-s@c1.part"), b"XXXX")?;
    let source = FakeSource::new(Remote::serving(b"complete-model", "c1"));
    source.ignore_ranges();
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    let path = cache.ensure_model(&ModelId::new("s"), &no_progress).await?;

    assert_eq!(
        (source.fetch_offsets(), fs::read(&path)?),
        (vec![4], b"complete-model".to_vec())
    );
    Ok(())
}

#[tokio::test]
async fn a_corrupt_partial_download_is_removed_and_the_next_attempt_restarts()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(".tmp-s@c1.part"), b"XXXX")?;
    let source = FakeSource::new(Remote::serving(b"complete-model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");

    let first = cache.ensure_model(&id, &no_progress).await;
    let left_behind = staging_files(dir.path());
    let path = cache.ensure_model(&id, &no_progress).await?;

    assert_matches!(first, Err(ModelStoreError::ChecksumMismatch { .. }));
    assert_eq!(
        (left_behind, source.fetch_offsets(), fs::read(&path)?),
        (Vec::<String>::new(), vec![4, 0], b"complete-model".to_vec())
    );
    Ok(())
}

#[tokio::test]
async fn removes_the_partial_download_of_an_older_revision()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(".tmp-s@c0.part"), b"older")?;
    fs::write(dir.path().join(".tmp-s-stream4@c0.part"), b"other model")?;
    let source = FakeSource::new(Remote::serving(b"complete-model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    cache.ensure_model(&ModelId::new("s"), &no_progress).await?;

    assert_eq!(
        (staging_files(dir.path()), source.fetch_offsets()),
        (vec![".tmp-s-stream4@c0.part".to_owned()], vec![0])
    );
    Ok(())
}

#[rstest]
#[case::does_not_fit(None, 5, Err((10, 5)))]
#[case::rest_of_a_partial_download_fits(Some(&b"0123"[..]), 6, Ok(()))]
#[tokio::test]
async fn checks_free_space_before_downloading(
    #[case] partial: Option<&[u8]>,
    #[case] free: u64,
    #[case] expected: Result<(), (u64, u64)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    if let Some(partial) = partial {
        fs::write(dir.path().join(".tmp-s@c1.part"), partial)?;
    }
    let source = FakeSource::new(Remote::serving(b"0123456789", "c1"));
    let cache = cache_with(dir.path(), &source, EnospcAfterBytes::with_free_space(free));

    let result = cache
        .ensure_model(&ModelId::new("s"), &no_progress)
        .await
        .map(|_| ())
        .map_err(|err| match err {
            ModelStoreError::InsufficientSpace {
                needed, available, ..
            } => Ok((needed, available)),
            other => Err(other.to_string()),
        });

    assert_eq!(result, expected.map_err(Ok));
    Ok(())
}

#[tokio::test]
async fn truncated_cached_file_is_not_trusted() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"complete-model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    let path = cache.ensure_model(&id, &no_progress).await?;

    fs::write(&path, b"compl")?;

    assert_eq!(cache.cached_path(&id), None);
    let repaired = cache.ensure_model(&id, &no_progress).await?;
    assert_eq!(fs::read(repaired)?, b"complete-model");
    Ok(())
}

#[tokio::test]
async fn removes_stale_staging_files_only() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let stale = dir.path().join(".tmp-s-999-1.part");
    let fresh = dir.path().join(".tmp-s-998-1.part");
    fs::write(&stale, b"old")?;
    fs::write(&fresh, b"new")?;
    fs::File::options()
        .write(true)
        .open(&stale)?
        .set_modified(SystemTime::now() - Duration::from_hours(8 * 24))?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    cache.ensure_model(&ModelId::new("s"), &no_progress).await?;

    assert_eq!(
        staging_files(dir.path()),
        vec![".tmp-s-998-1.part".to_owned()]
    );
    Ok(())
}

#[rstest]
#[case::complete_and_correct(&b"complete-model"[..], Vec::new())]
#[case::complete_but_wrong(&b"complete-mode!"[..], vec![0])]
#[tokio::test]
async fn a_partial_download_with_every_byte_is_checked_without_a_range_request(
    #[case] partial: &[u8],
    #[case] fetches: Vec<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(".tmp-s@c1.part"), partial)?;
    let source = FakeSource::new(Remote::serving(b"complete-model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    let path = cache.ensure_model(&ModelId::new("s"), &no_progress).await?;

    assert_eq!(
        (
            source.fetch_offsets(),
            fs::read(&path)?,
            staging_files(dir.path())
        ),
        (fetches, b"complete-model".to_vec(), Vec::<String>::new())
    );
    Ok(())
}

#[rstest::rstest]
#[case::partial(".tmp-s-stream4@c0ffee.part", Some(("s-stream4", "c0ffee")))]
#[case::manifest_staging(".tmp-manifest-4242.part", None)]
#[case::not_a_commit(".tmp-s@main.part", None)]
#[case::not_staging("depthpro2-s.onnx", None)]
fn partial_files_are_recognised_by_their_name(
    #[case] name: &str,
    #[case] expected: Option<(&str, &str)>,
) {
    let expected = expected.map(|(id, commit)| PartialFile {
        id: ModelId::new(id),
        commit: test_commit(commit),
    });
    let parsed = PartialFile::parse(name);

    assert_eq!(
        (parsed.as_ref().map(PartialFile::file_name), parsed),
        (expected.as_ref().map(|_| name.to_owned()), expected)
    );
}

/// A cache for model `s`, pinned to the revision that `source` serves now.
fn pinned_cache(
    dir: &Path,
    source: &Arc<FakeSource>,
    pinned: &[u8],
    commit: &str,
) -> ModelCache<Arc<FakeSource>> {
    let pinned = RemoteRevision {
        commit: test_commit(commit),
        sha256: sha256_of(pinned),
        size: pinned.len() as u64,
    };
    ModelCache::new(
        dir,
        vec![KnownModelSpec {
            pinned: Some(pinned),
            ..spec("s")
        }],
        Arc::clone(source),
        Arc::new(OsStagingStorage),
    )
}

#[tokio::test]
async fn a_pinned_model_is_first_downloaded_at_its_pin_without_asking_for_the_newest()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"pinned-bytes", "c1"));
    let cache = pinned_cache(dir.path(), &source, b"pinned-bytes", "c1");
    source.set(Remote::serving(b"newer-bytes", "c2"));

    let path = cache.ensure_model(&ModelId::new("s"), &no_progress).await?;

    assert_eq!(
        (fs::read(path)?, source.requests()),
        (b"pinned-bytes".to_vec(), (0, 1))
    );
    Ok(())
}

#[tokio::test]
async fn a_download_that_differs_from_the_pin_is_rejected() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"tampered-bytes", "c1"));
    let cache = pinned_cache(dir.path(), &source, b"pinned-bytes!!", "c1");
    let id = ModelId::new("s");

    let result = cache.ensure_model(&id, &no_progress).await;

    assert_matches!(result, Err(ModelStoreError::ChecksumMismatch { .. }));
    assert_eq!(cache.cached_path(&id), None);
    Ok(())
}

#[tokio::test]
async fn a_refresh_moves_the_lock_and_later_downloads_use_the_locked_revision()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"pinned-bytes", "c1"));
    let cache = pinned_cache(dir.path(), &source, b"pinned-bytes", "c1");
    let id = ModelId::new("s");
    cache.ensure_model(&id, &no_progress).await?;

    source.set(Remote::serving(b"refreshed-bytes", "c2"));
    let refreshed = cache.refresh_model(&id, &no_progress).await?;
    let after_refresh = fs::read(refreshed.path())?;
    cache.remove_model(&id)?;
    source.set(Remote::serving(b"newest-bytes", "c3"));
    let path = cache.ensure_model(&id, &no_progress).await?;

    assert_eq!(
        (after_refresh, fs::read(path)?),
        (b"refreshed-bytes".to_vec(), b"refreshed-bytes".to_vec())
    );
    Ok(())
}

#[tokio::test]
async fn an_unreadable_manifest_is_kept_beside_the_new_one()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model-v1-bytes", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    fs::write(dir.path().join("manifest.json"), b"{ not a manifest")?;

    cache.ensure_model(&id, &no_progress).await?;

    assert_eq!(
        (
            fs::read(dir.path().join("manifest.json.unreadable"))?,
            cache.cached_path(&id).is_some(),
        ),
        (b"{ not a manifest".to_vec(), true)
    );
    Ok(())
}

#[tokio::test]
async fn a_variant_is_kept_for_the_model_file_that_it_came_from()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model-v1-bytes", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    cache.ensure_model(&id, &no_progress).await?;
    let staging = cache
        .variant_staging_path(&id, VariantKind::HalfPrecision)
        .ok_or("the cache knows the model")?;
    fs::write(&staging, b"variant")?;
    let checked = CheckEnvironment("driver 3".to_owned());
    let updated = CheckEnvironment("driver 4".to_owned());

    let installed = cache.install_variant(
        &id,
        VariantKind::HalfPrecision,
        &["node_MatMul_250".to_owned()],
        ExecutionProvider::Migraphx,
        &checked,
    )?;
    let variant = |provider, environment| {
        cache.variant(&id, VariantKind::HalfPrecision, provider, environment)
    };
    let found = variant(ExecutionProvider::Migraphx, &checked);
    let elsewhere = variant(ExecutionProvider::WebGpu, &checked);
    let new_driver = variant(ExecutionProvider::Migraphx, &updated);
    source.set(Remote::serving(b"model-v2-upgraded", "c2"));
    cache.refresh_model(&id, &no_progress).await?;

    assert_eq!(
        (
            found,
            elsewhere,
            new_driver,
            variant(ExecutionProvider::Migraphx, &checked),
            installed.exists(),
            staging.exists()
        ),
        (Some(installed.clone()), None, None, None, false, false)
    );
    Ok(())
}

#[tokio::test]
async fn variants_for_different_providers_keep_their_own_files()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    let kind = VariantKind::HalfPrecision;
    let checked = CheckEnvironment("driver 3".to_owned());
    cache.ensure_model(&id, &no_progress).await?;
    let staging = cache.variant_staging_path(&id, kind).ok_or("known model")?;

    fs::write(&staging, b"calibrated")?;
    let migraphx = cache.install_variant(&id, kind, &[], ExecutionProvider::Migraphx, &checked)?;
    fs::write(&staging, b"measured")?;
    let webgpu = cache.install_variant(
        &id,
        kind,
        &["matmul".to_owned()],
        ExecutionProvider::WebGpu,
        &checked,
    )?;

    assert_eq!(
        (
            cache.variant(&id, kind, ExecutionProvider::Migraphx, &checked),
            cache.variant(&id, kind, ExecutionProvider::WebGpu, &checked),
            fs::read(&migraphx)?,
            fs::read(&webgpu)?,
        ),
        (
            Some(migraphx),
            Some(webgpu),
            b"calibrated".to_vec(),
            b"measured".to_vec()
        ),
    );
    Ok(())
}

#[tokio::test]
async fn a_speed_rejection_applies_to_the_model_and_backend_that_were_timed()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    let kind = VariantKind::HalfPrecision;
    let checked = CheckEnvironment("driver 3".to_owned());
    let updated = CheckEnvironment("driver 4".to_owned());
    let rejection = VariantCheck::TooSlow {
        original_median: Duration::from_millis(100),
        variant_median: Duration::from_millis(101),
    };
    cache.ensure_model(&id, &no_progress).await?;
    cache.reject_variant(&id, kind, ExecutionProvider::WebGpu, &checked, rejection)?;

    let lookup = |provider, environment| cache.variant_rejection(&id, kind, provider, environment);
    let same_backend = lookup(ExecutionProvider::WebGpu, &checked);
    let other_backend = lookup(ExecutionProvider::Cuda, &checked);
    let new_driver = lookup(ExecutionProvider::WebGpu, &updated);
    source.set(Remote::serving(b"new model", "c2"));
    cache.refresh_model(&id, &no_progress).await?;

    assert_eq!(
        (
            same_backend,
            other_backend,
            new_driver,
            lookup(ExecutionProvider::WebGpu, &checked)
        ),
        (Some(rejection), None, None, None)
    );
    Ok(())
}

#[tokio::test]
async fn removing_a_model_removes_its_variants() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = FakeSource::new(Remote::serving(b"model-v1-bytes", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));
    let id = ModelId::new("s");
    cache.ensure_model(&id, &no_progress).await?;
    let staging = cache
        .variant_staging_path(&id, VariantKind::HalfPrecision)
        .ok_or("the cache knows the model")?;
    fs::write(&staging, b"variant")?;
    let installed = cache.install_variant(
        &id,
        VariantKind::HalfPrecision,
        &[],
        ExecutionProvider::Migraphx,
        &CheckEnvironment("driver 3".to_owned()),
    )?;
    let existed = installed.exists();

    cache.remove_model(&id)?;

    assert_eq!(
        (
            existed,
            cache.variant(
                &id,
                VariantKind::HalfPrecision,
                ExecutionProvider::Migraphx,
                &CheckEnvironment("driver 3".to_owned())
            ),
            installed.exists()
        ),
        (true, None, false)
    );
    Ok(())
}
