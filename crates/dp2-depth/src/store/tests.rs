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
use dp2_core::ModelId;
use pretty_assertions::assert_eq;
use rstest::rstest;
use tokio::io::AsyncWrite;

use super::{
    ModelCache, ModelStoreError, OsStagingStorage, RefreshOutcome, StagingFile, StagingStorage,
    is_disk_full_error,
};
use crate::{
    RemoteRevision,
    fakes::{FakeSource, Remote, sha256_of, spec, staging_files},
};

/// Staging storage whose files accept `limit` bytes and then fail with
/// `ENOSPC`.
struct EnospcAfterBytes {
    limit: Mutex<Option<usize>>,
}

impl EnospcAfterBytes {
    fn new(limit: Option<usize>) -> Arc<Self> {
        Arc::new(Self {
            limit: Mutex::new(limit),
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
    fn create_staging(&self, path: &Path) -> io::Result<Box<dyn StagingFile>> {
        let remaining = *self
            .limit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(Box::new(LimitedFile {
            file: fs::File::create(path)?,
            remaining,
        }))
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
        commit: "c2".into(),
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

#[rstest]
#[case::checksum("checksum")]
#[case::truncated("truncated")]
#[case::oversized("oversized")]
#[tokio::test]
async fn rejects_corrupt_initial_download(
    #[case] kind: &str,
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
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
    Ok(())
}

#[rstest]
#[case::checksum("checksum")]
#[case::truncated("truncated")]
#[case::offline("offline")]
#[tokio::test]
async fn failed_refresh_keeps_cached_model(
    #[case] kind: &str,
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
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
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
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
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
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
    Ok(())
}

#[tokio::test]
async fn cancelled_download_removes_its_staging_file() -> Result<(), Box<dyn std::error::Error>> {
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
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    let result = tokio::time::timeout(
        Duration::from_millis(50),
        cache.ensure_model(&ModelId::new("s"), &no_progress),
    )
    .await;

    assert_matches!(result, Err(_));
    assert_eq!(staging_files(dir.path()), Vec::<String>::new());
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
        .set_modified(SystemTime::now() - Duration::from_secs(3600))?;
    let source = FakeSource::new(Remote::serving(b"model", "c1"));
    let cache = cache_with(dir.path(), &source, Arc::new(OsStagingStorage));

    cache.ensure_model(&ModelId::new("s"), &no_progress).await?;

    assert_eq!(
        staging_files(dir.path()),
        vec![".tmp-s-998-1.part".to_owned()]
    );
    Ok(())
}
