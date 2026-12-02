// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Downloads through the real HTTP client from a local Hub stand-in.

use std::{net::SocketAddr, path::Path, sync::Arc};

use assert_matches::assert_matches;
use dp2_core::{ModelId, ModelTier};
use dp2_depth::{
    HfModelSource, KnownModelSpec, ModelCache, ModelStoreError, OsStagingStorage, RefreshOutcome,
    RemoteError, RemoteFile, Url,
};
use dp2_test_hub::{COMMIT, HostedFile, HubMode, TestHub};
use pretty_assertions::assert_eq;
use tokio::net::TcpListener;

const MODEL_PATH: &str = "/owner/repo/resolve/main/onnx/model.onnx";

fn spec() -> KnownModelSpec {
    KnownModelSpec {
        id: ModelId::new("s"),
        filename: "depthpro2-s.onnx".into(),
        name: "Depth Pro 2 S".into(),
        size_label: "24M".into(),
        tier: ModelTier::Small,
        streaming: false,
        description: "Test model".into(),
        remote: RemoteFile {
            repository: "owner/repo".into(),
            path: "onnx/model.onnx".into(),
        },
        pinned: None,
    }
}

/// Starts a hub that serves `contents` as the test model and returns it with
/// its address.
async fn start_hub(
    dir: &Path,
    contents: &[u8],
) -> Result<(Arc<TestHub>, SocketAddr), Box<dyn std::error::Error>> {
    let file = dir.join("hosted.onnx");
    std::fs::write(&file, contents)?;
    let mut hub = TestHub::new(64 * 1024 * 1024, 1024);
    hub.host("owner/repo", "onnx/model.onnx", HostedFile::open(&file)?);
    let hub = Arc::new(hub);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    tokio::spawn(Arc::clone(&hub).serve(listener));
    Ok((hub, address))
}

fn cache(
    dir: &Path,
    address: SocketAddr,
) -> Result<ModelCache<HfModelSource>, Box<dyn std::error::Error>> {
    let endpoint = Url::parse(&format!("http://{address}"))?;
    Ok(ModelCache::new(
        dir,
        vec![spec()],
        HfModelSource::with_endpoint(&endpoint)?,
        Arc::new(OsStagingStorage),
    ))
}

#[tokio::test]
async fn downloads_once_and_refreshes_with_a_single_head_request()
-> Result<(), Box<dyn std::error::Error>> {
    let hub_dir = tempfile::tempdir()?;
    let cache_dir = tempfile::tempdir()?;
    let (hub, address) = start_hub(hub_dir.path(), b"depth model bytes").await?;
    let cache = cache(cache_dir.path(), address)?;
    let id = ModelId::new("s");

    let path = cache.ensure_model(&id, &|_, _| {}).await?;
    let refreshed = cache.refresh_model(&id, &|_, _| {}).await?;

    assert_eq!(
        (std::fs::read(&path)?, refreshed, hub.requests()),
        (
            b"depth model bytes".to_vec(),
            RefreshOutcome::UpToDate { path: path.clone() },
            vec![
                format!("HEAD {MODEL_PATH}"),
                format!("GET /owner/repo/resolve/{COMMIT}/onnx/model.onnx"),
                "GET /cdn/owner/repo/onnx/model.onnx".to_owned(),
                format!("HEAD {MODEL_PATH}"),
            ]
        )
    );
    Ok(())
}

#[tokio::test]
async fn rejects_a_corrupted_download() -> Result<(), Box<dyn std::error::Error>> {
    let hub_dir = tempfile::tempdir()?;
    let cache_dir = tempfile::tempdir()?;
    let (hub, address) = start_hub(hub_dir.path(), b"depth model bytes").await?;
    hub.set_mode(HubMode::Corrupt);
    let cache = cache(cache_dir.path(), address)?;

    let result = cache.ensure_model(&ModelId::new("s"), &|_, _| {}).await;

    assert_matches!(result, Err(ModelStoreError::ChecksumMismatch { .. }));
    assert_eq!(cache.cached_path(&ModelId::new("s")), None);
    Ok(())
}

#[tokio::test]
async fn keeps_the_cached_model_while_the_hub_is_offline() -> Result<(), Box<dyn std::error::Error>>
{
    let hub_dir = tempfile::tempdir()?;
    let cache_dir = tempfile::tempdir()?;
    let (hub, address) = start_hub(hub_dir.path(), b"depth model bytes").await?;
    let cache = cache(cache_dir.path(), address)?;
    let id = ModelId::new("s");
    let path = cache.ensure_model(&id, &|_, _| {}).await?;

    hub.set_mode(HubMode::Offline);
    let refreshed = cache.refresh_model(&id, &|_, _| {}).await?;
    let fresh = cache_dir.path().join("fresh");
    let uncached = self::cache(&fresh, address)?
        .ensure_model(&id, &|_, _| {})
        .await;

    assert_matches!(refreshed, RefreshOutcome::FallbackToCached { path: ref p, .. } if p == &path);
    assert_matches!(
        uncached,
        Err(ModelStoreError::Remote(RemoteError::Status {
            status: 503,
            ..
        }))
    );
    Ok(())
}

#[tokio::test]
async fn resumes_a_partial_download_with_a_range_request() -> Result<(), Box<dyn std::error::Error>>
{
    let hub_dir = tempfile::tempdir()?;
    let cache_dir = tempfile::tempdir()?;
    let (hub, address) = start_hub(hub_dir.path(), b"depth model bytes").await?;
    std::fs::write(
        cache_dir.path().join(format!(".tmp-s@{COMMIT}.part")),
        b"depth ",
    )?;
    let cache = cache(cache_dir.path(), address)?;
    let first_progress = std::sync::Mutex::new(None);

    let path = cache
        .ensure_model(&ModelId::new("s"), &|received, total| {
            first_progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_or_insert((received, total));
        })
        .await?;

    // Progress starting at 6 shows that the hub's 206 reply was appended,
    // not a whole file downloaded again.
    assert_eq!(
        (
            std::fs::read(&path)?,
            hub.requests(),
            *first_progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        ),
        (
            b"depth model bytes".to_vec(),
            vec![
                format!("HEAD {MODEL_PATH}"),
                format!("GET /owner/repo/resolve/{COMMIT}/onnx/model.onnx (bytes=6-)"),
                "GET /cdn/owner/repo/onnx/model.onnx (bytes=6-)".to_owned(),
            ],
            Some((6, 17)),
        )
    );
    Ok(())
}

#[tokio::test]
async fn a_complete_partial_download_needs_no_download_request()
-> Result<(), Box<dyn std::error::Error>> {
    let hub_dir = tempfile::tempdir()?;
    let cache_dir = tempfile::tempdir()?;
    let (hub, address) = start_hub(hub_dir.path(), b"depth model bytes").await?;
    std::fs::write(
        cache_dir.path().join(format!(".tmp-s@{COMMIT}.part")),
        b"depth model bytes",
    )?;
    let cache = cache(cache_dir.path(), address)?;

    let path = cache.ensure_model(&ModelId::new("s"), &|_, _| {}).await?;

    assert_eq!(
        (std::fs::read(&path)?, hub.requests()),
        (
            b"depth model bytes".to_vec(),
            vec![format!("HEAD {MODEL_PATH}")]
        )
    );
    Ok(())
}

#[tokio::test]
async fn a_download_cut_off_mid_body_is_resumed_from_where_it_stopped()
-> Result<(), Box<dyn std::error::Error>> {
    let hub_dir = tempfile::tempdir()?;
    let cache_dir = tempfile::tempdir()?;
    let (hub, address) = start_hub(hub_dir.path(), b"depth model bytes").await?;
    let cache = cache(cache_dir.path(), address)?;
    let id = ModelId::new("s");
    hub.set_mode(HubMode::Interrupted);

    let interrupted = cache.ensure_model(&id, &|_, _| {}).await;
    let partial = std::fs::read(cache_dir.path().join(format!(".tmp-s@{COMMIT}.part")))?;
    hub.set_mode(HubMode::Normal);
    let path = cache.ensure_model(&id, &|_, _| {}).await?;

    assert_matches!(interrupted, Err(ModelStoreError::Remote(_)));
    assert_eq!(
        (
            partial,
            std::fs::read(&path)?,
            hub.requests().last().cloned()
        ),
        (
            b"depth mo".to_vec(),
            b"depth model bytes".to_vec(),
            Some("GET /cdn/owner/repo/onnx/model.onnx (bytes=8-)".to_owned()),
        )
    );
    Ok(())
}
