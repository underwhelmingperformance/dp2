// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use dp2_core::{DepthError, ModelDescriptor, ModelId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::{info, warn};

/// Default ONNX model filename and remote download specification for a known
/// Depth Pro 2 release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownModelSpec {
    /// Stable model identifier (for example `"s"`, `"s-stream4"`, or `"b"`).
    pub id: ModelId,
    /// Filename stored inside the local model cache directory.
    pub filename: String,
    /// Human-readable display name.
    pub name: String,
    /// Concise model size label (for example `"S (24M)"`).
    pub size_label: String,
    /// Short description of speed and quality trade-offs.
    pub description: String,
    /// HTTPS download URL for the ONNX graph.
    pub url: String,
    /// Optional expected lowercase hexadecimal SHA-256 digest.
    pub expected_sha256: Option<String>,
}

impl KnownModelSpec {
    /// Converts this specification into a [`ModelDescriptor`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::builtin_model_specs;
    ///
    /// let spec = &builtin_model_specs()[0];
    /// let desc = spec.descriptor(true);
    /// assert_eq!(desc.id, spec.id);
    /// assert!(desc.available);
    /// ```
    #[must_use]
    pub fn descriptor(&self, available: bool) -> ModelDescriptor {
        ModelDescriptor {
            id: self.id.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            size_label: self.size_label.clone(),
            available,
        }
    }
}

/// Returns the built-in catalog of downloadable Depth Pro 2 ONNX models.
///
/// # Examples
///
/// ```
/// use dp2_depth::builtin_model_specs;
///
/// let specs = builtin_model_specs();
/// assert!(specs.iter().any(|s| s.id.as_str() == "s"));
/// assert!(specs.iter().any(|s| s.id.as_str() == "b"));
/// ```
#[must_use]
pub fn builtin_model_specs() -> Vec<KnownModelSpec> {
    vec![
        KnownModelSpec {
            id: ModelId::new("s"),
            filename: "depthpro2-s.onnx".into(),
            name: "Depth Pro 2 S".into(),
            size_label: "S (24M)".into(),
            description: "Fast 24M-parameter Depth Pro 2 model".into(),
            url: "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/main/onnx/model.onnx".into(),
            expected_sha256: None,
        },
        KnownModelSpec {
            id: ModelId::new("s-stream4"),
            filename: "depthpro2-s-stream4.onnx".into(),
            name: "Depth Pro 2 S (Streaming)".into(),
            size_label: "S (24M)".into(),
            description: "Temporally consistent streaming 24M Depth Pro 2 model".into(),
            url: "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/main/onnx/model_stream4.onnx".into(),
            expected_sha256: None,
        },
        KnownModelSpec {
            id: ModelId::new("b"),
            filename: "depthpro2-b.onnx".into(),
            name: "Depth Pro 2 B".into(),
            size_label: "B (97M)".into(),
            description: "Balanced 97M-parameter Depth Pro 2 model".into(),
            url: "https://huggingface.co/christianengel/DepthPro2-B-ONNX/resolve/main/onnx/model.onnx".into(),
            expected_sha256: None,
        },
        KnownModelSpec {
            id: ModelId::new("b-stream4"),
            filename: "depthpro2-b-stream4.onnx".into(),
            name: "Depth Pro 2 B (Streaming)".into(),
            size_label: "B (97M)".into(),
            description: "Temporally consistent streaming 97M Depth Pro 2 model".into(),
            url: "https://huggingface.co/christianengel/DepthPro2-B-ONNX/resolve/main/onnx/model_stream4.onnx".into(),
            expected_sha256: None,
        },
        KnownModelSpec {
            id: ModelId::new("l"),
            filename: "depthpro2-l.onnx".into(),
            name: "Depth Pro 2 L".into(),
            size_label: "L (334M)".into(),
            description: "High-detail 334M-parameter Depth Pro 2 model".into(),
            url: "https://huggingface.co/christianengel/DepthPro2-L-ONNX/resolve/main/onnx/model.onnx".into(),
            expected_sha256: None,
        },
        KnownModelSpec {
            id: ModelId::new("h"),
            filename: "depthpro2-h.onnx".into(),
            name: "Depth Pro 2 H+".into(),
            size_label: "H+ (872M)".into(),
            description: "Highest-accuracy 872M-parameter Depth Pro 2 model".into(),
            url: "https://huggingface.co/christianengel/DepthPro2-H-ONNX/resolve/main/onnx/model.onnx".into(),
            expected_sha256: None,
        },
    ]
}

/// Errors produced by [`ModelCache`] and [`ModelDownloader`].
#[derive(Debug, Error)]
pub enum ModelStoreError {
    /// Requested model identifier is not present in the store's known specs.
    #[error("unknown downloadable Depth Pro 2 model '{0}'")]
    UnknownModel(String),
    /// The disk ran out of space, or a quota was exceeded, while writing to
    /// the cache.
    #[error("insufficient disk space while writing '{}': {source}", path.display())]
    DiskFull {
        /// Path that could not be written.
        path: PathBuf,
        /// Underlying operating system I/O error.
        #[source]
        source: io::Error,
    },
    /// General filesystem I/O failure while managing the local cache.
    #[error("model cache I/O error at '{}': {source}", path.display())]
    Io {
        /// Path associated with the failure.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Network or HTTP failure while fetching a model.
    #[error("failed to fetch model from remote server: {0}")]
    Network(String),
    /// Remote server returned zero bytes for a model file.
    #[error("downloaded model '{id}' was empty")]
    EmptyDownload {
        /// Identifier of the model.
        id: String,
    },
    /// Downloaded bytes did not match the expected SHA-256 digest.
    #[error("checksum mismatch for model '{id}': expected {expected}, got {actual}")]
    ChecksumMismatch {
        /// Identifier of the model.
        id: String,
        /// Expected SHA-256 digest.
        expected: String,
        /// Observed SHA-256 digest.
        actual: String,
    },
    /// Failed to parse or serialise the local cache manifest.
    #[error("invalid model cache manifest: {0}")]
    Manifest(#[from] serde_json::Error),
}

impl From<ModelStoreError> for DepthError {
    fn from(value: ModelStoreError) -> Self {
        Self::Inference(value.to_string())
    }
}

/// Returns `true` when `err` indicates that the destination filesystem ran out
/// of space or that a disk quota was exceeded. The standard library maps
/// `ENOSPC` to [`io::ErrorKind::StorageFull`] and `EDQUOT` to
/// [`io::ErrorKind::QuotaExceeded`] on every Unix platform.
///
/// # Examples
///
/// ```
/// use std::io;
///
/// use dp2_depth::is_disk_full_error;
///
/// let enospc = io::Error::new(io::ErrorKind::StorageFull, "no space left");
/// assert!(is_disk_full_error(&enospc));
/// assert!(!is_disk_full_error(&io::Error::new(
///     io::ErrorKind::NotFound,
///     "missing"
/// )));
/// ```
#[must_use]
pub fn is_disk_full_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    )
}

fn classify_io_error(path: PathBuf, source: io::Error) -> ModelStoreError {
    if is_disk_full_error(&source) {
        ModelStoreError::DiskFull { path, source }
    } else {
        ModelStoreError::Io { path, source }
    }
}

/// Result returned by a [`ModelDownloader`] transfer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadResponse {
    /// Remote resource matched `if_none_match` (HTTP 304 Not Modified).
    NotModified,
    /// Remote payload was streamed into the caller's writer.
    Downloaded {
        /// Total bytes written to the sink.
        bytes_written: u64,
        /// Optional `ETag` header returned by the server.
        etag: Option<String>,
    },
}

/// Dependency-injection port for downloading remote ONNX model files.
pub trait ModelDownloader: Send + Sync {
    /// Streams the resource at `url` into `writer`.
    ///
    /// When `if_none_match` is supplied and the remote server confirms the
    /// asset has not changed, implementations return
    /// [`DownloadResponse::NotModified`] without writing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError::Network`] on transport or HTTP failures, or
    /// [`ModelStoreError::DiskFull`] / [`ModelStoreError::Io`] if writing into
    /// `writer` fails.
    fn download_to_writer(
        &self,
        url: &str,
        if_none_match: Option<&str>,
        writer: &mut dyn Write,
    ) -> Result<DownloadResponse, ModelStoreError>;
}

/// Production HTTP/HTTPS [`ModelDownloader`] backed by `ureq`.
#[derive(Debug, Clone)]
pub struct HttpModelDownloader {
    agent: ureq::Agent,
}

impl Default for HttpModelDownloader {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpModelDownloader {
    /// Creates an HTTP downloader with sensible connection timeouts.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::HttpModelDownloader;
    ///
    /// let _downloader = HttpModelDownloader::new();
    /// ```
    #[must_use]
    pub fn new() -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .build();
        Self {
            agent: ureq::Agent::new_with_config(config),
        }
    }
}

impl ModelDownloader for HttpModelDownloader {
    fn download_to_writer(
        &self,
        url: &str,
        if_none_match: Option<&str>,
        writer: &mut dyn Write,
    ) -> Result<DownloadResponse, ModelStoreError> {
        let mut req = self
            .agent
            .get(url)
            .header("User-Agent", concat!("dp2/", env!("CARGO_PKG_VERSION")));
        if let Some(etag) = if_none_match {
            req = req.header("If-None-Match", etag);
        }

        let response = req
            .call()
            .map_err(|err| ModelStoreError::Network(format!("{url}: {err}")))?;

        if response.status().as_u16() == 304 {
            return Ok(DownloadResponse::NotModified);
        }

        let etag = response
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(ToOwned::to_owned);

        let mut reader = response.into_body().into_reader();
        let mut buf = vec![0_u8; 64 * 1024];
        let mut total = 0_u64;

        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|err| ModelStoreError::Network(format!("stream read error: {err}")))?;
            if n == 0 {
                break;
            }
            writer
                .write_all(&buf[..n])
                .map_err(|err| classify_io_error(PathBuf::from(url), err))?;
            total += n as u64;
        }

        Ok(DownloadResponse::Downloaded {
            bytes_written: total,
            etag,
        })
    }
}

/// Dependency-injection port for creating staging files in the cache directory.
///
/// The default [`OsStagingStorage`] opens a real temporary file beside the
/// destination so the final rename is atomic. Tests can inject a custom
/// implementation that fails mid-write with `ENOSPC`.
pub trait StagingStorage: Send + Sync {
    /// Opens a writable staging file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the staging file cannot be created.
    fn create_staging(&self, path: &Path) -> io::Result<Box<dyn StagingFile>>;
}

/// Writable temporary file handle that can flush and sync before atomic rename.
pub trait StagingFile: Write + Send {
    /// Flushes buffered bytes and synchronises them to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if flushing or syncing fails (for example
    /// `ENOSPC`).
    fn finish(&mut self) -> io::Result<()>;
}

struct OsStagingFile(File);

impl Write for OsStagingFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl StagingFile for OsStagingFile {
    fn finish(&mut self) -> io::Result<()> {
        self.0.flush()?;
        self.0.sync_all()
    }
}

/// Default filesystem-backed [`StagingStorage`].
#[derive(Debug, Default, Clone, Copy)]
pub struct OsStagingStorage;

impl StagingStorage for OsStagingStorage {
    fn create_staging(&self, path: &Path) -> io::Result<Box<dyn StagingFile>> {
        let file = File::create(path)?;
        Ok(Box::new(OsStagingFile(file)))
    }
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    fn finalise_hex(self) -> (W, String, u64) {
        let digest = self.hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        (self.inner, hex, self.bytes)
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Outcome of refreshing a single cached or downloadable Depth Pro 2 model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// A new or updated model file was downloaded and atomically installed.
    Updated {
        /// Local filesystem path to the installed model.
        path: PathBuf,
        /// Lowercase hexadecimal SHA-256 digest of the installed file.
        sha256: String,
    },
    /// The cached model already matched the remote server (`304 Not Modified`).
    UpToDate {
        /// Local filesystem path to the cached model.
        path: PathBuf,
    },
    /// Refreshing failed (for example offline or `ENOSPC`), so the previously
    /// downloaded cached model was preserved and remains active.
    FallbackToCached {
        /// Local filesystem path to the preserved previous model.
        path: PathBuf,
        /// Human-readable reason explaining why the refresh could not complete.
        warning: String,
    },
}

impl RefreshOutcome {
    /// Returns the usable local model path for this outcome.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::{Path, PathBuf};
    ///
    /// use dp2_depth::RefreshOutcome;
    ///
    /// let outcome = RefreshOutcome::UpToDate {
    ///     path: PathBuf::from("/tmp/depthpro2-s.onnx"),
    /// };
    /// assert_eq!(outcome.path(), Path::new("/tmp/depthpro2-s.onnx"));
    /// ```
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::Updated { path, .. }
            | Self::UpToDate { path }
            | Self::FallbackToCached { path, .. } => path,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CacheManifest {
    models: BTreeMap<String, CachedModelMetadata>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedModelMetadata {
    filename: String,
    etag: Option<String>,
    sha256: String,
    size_bytes: u64,
    updated_unix_secs: u64,
}

/// Atomic local cache and safe refresher for Depth Pro 2 ONNX models.
///
/// Downloads are staged into temporary `.part` files inside the same cache
/// directory so the final `rename` stays atomic. If a refresh fails due to
/// `ENOSPC`, network loss, or checksum mismatch, the temporary file is removed
/// and any previously downloaded version remains intact.
pub struct ModelCache {
    cache_dir: PathBuf,
    specs: BTreeMap<ModelId, KnownModelSpec>,
    downloader: Arc<dyn ModelDownloader>,
    storage: Arc<dyn StagingStorage>,
    lock: Mutex<()>,
    temp_counter: AtomicU64,
}

impl ModelCache {
    /// Creates a model cache backed by `cache_dir` and the default
    /// [`HttpModelDownloader`] and [`OsStagingStorage`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCache;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(dir.path());
    /// assert!(!cache.known_specs().is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self::with_backends(
            cache_dir,
            builtin_model_specs(),
            Arc::new(HttpModelDownloader::new()),
            Arc::new(OsStagingStorage),
        )
    }

    /// Creates a model cache with injected model specs, downloader, and
    /// staging storage for deterministic testing.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_depth::{HttpModelDownloader, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::with_backends(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     Arc::new(HttpModelDownloader::new()),
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(cache.cache_dir(), dir.path());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn with_backends(
        cache_dir: impl Into<PathBuf>,
        specs: Vec<KnownModelSpec>,
        downloader: Arc<dyn ModelDownloader>,
        storage: Arc<dyn StagingStorage>,
    ) -> Self {
        let specs = specs.into_iter().map(|s| (s.id.clone(), s)).collect();
        Self {
            cache_dir: cache_dir.into(),
            specs,
            downloader,
            storage,
            lock: Mutex::new(()),
            temp_counter: AtomicU64::new(1),
        }
    }

    /// Returns the local cache directory path.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use dp2_depth::ModelCache;
    ///
    /// let cache = ModelCache::new("/tmp/dp2-models");
    /// assert_eq!(cache.cache_dir(), Path::new("/tmp/dp2-models"));
    /// ```
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Returns all known downloadable model specifications.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCache;
    ///
    /// let cache = ModelCache::new("/tmp/dp2-models");
    /// assert!(cache.known_specs().iter().any(|s| s.id.as_str() == "s"));
    /// ```
    #[must_use]
    pub fn known_specs(&self) -> Vec<KnownModelSpec> {
        self.specs.values().cloned().collect()
    }

    /// Returns the local path to `id` if it is already present and non-empty
    /// in the cache directory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    /// use dp2_depth::ModelCache;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(dir.path());
    /// assert_eq!(cache.cached_path(&ModelId::new("s")), None);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn cached_path(&self, id: &ModelId) -> Option<PathBuf> {
        let spec = self.specs.get(id)?;
        let target = self.cache_dir.join(&spec.filename);
        let meta = fs::metadata(&target).ok()?;
        (meta.is_file() && meta.len() > 0).then_some(target)
    }

    /// Ensures `id` is available locally, returning the cached file immediately
    /// when present or downloading it atomically if missing.
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError`] if `id` is unknown or the initial download
    /// fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    /// use dp2_depth::ModelCache;
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("depthpro2-s.onnx"), b"cached-model")?;
    /// let cache = ModelCache::new(dir.path());
    /// let path = cache.ensure_model(&ModelId::new("s"))?;
    /// assert_eq!(path, dir.path().join("depthpro2-s.onnx"));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ensure_model(&self, id: &ModelId) -> Result<PathBuf, ModelStoreError> {
        if let Some(existing) = self.cached_path(id) {
            return Ok(existing);
        }
        let outcome = self.refresh_model(id)?;
        Ok(outcome.path().to_path_buf())
    }

    /// Refreshes `id` from its remote source, preserving any existing cached
    /// version if downloading fails (including `ENOSPC` or offline errors).
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError`] if `id` is unknown, or if the download fails
    /// and no previously cached copy exists on disk.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    /// use dp2_depth::ModelCache;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(dir.path());
    /// assert!(cache.refresh_model(&ModelId::new("unknown")).is_err());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn refresh_model(&self, id: &ModelId) -> Result<RefreshOutcome, ModelStoreError> {
        let _guard = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let spec = self
            .specs
            .get(id)
            .ok_or_else(|| ModelStoreError::UnknownModel(id.to_string()))?
            .clone();

        let target_path = self.cache_dir.join(&spec.filename);
        let existing_cached = fs::metadata(&target_path).is_ok_and(|m| m.is_file() && m.len() > 0);

        if let Err(err) = fs::create_dir_all(&self.cache_dir) {
            let store_err = classify_io_error(self.cache_dir.clone(), err);
            return fallback_or_err(existing_cached, target_path, id, store_err);
        }

        let mut manifest = self.load_manifest();
        let cached_etag = if existing_cached {
            manifest
                .models
                .get(id.as_str())
                .and_then(|entry| entry.etag.clone())
        } else {
            None
        };

        let attempt = self.stage_and_install(&spec, &target_path, cached_etag.as_deref());
        match attempt {
            Ok(InstallResult::NotModified) => {
                if existing_cached {
                    Ok(RefreshOutcome::UpToDate { path: target_path })
                } else {
                    Err(ModelStoreError::EmptyDownload { id: id.to_string() })
                }
            }
            Ok(InstallResult::Installed {
                etag,
                sha256,
                size_bytes,
            }) => {
                manifest.models.insert(
                    id.to_string(),
                    CachedModelMetadata {
                        filename: spec.filename,
                        etag,
                        sha256: sha256.clone(),
                        size_bytes,
                        updated_unix_secs: unix_now_secs(),
                    },
                );
                if let Err(err) = self.save_manifest(&manifest) {
                    warn!(model = %id, error = %err, "failed to persist model cache manifest");
                }
                info!(
                    model = %id,
                    path = %target_path.display(),
                    size_bytes,
                    "installed Depth Pro 2 model into cache"
                );
                Ok(RefreshOutcome::Updated {
                    path: target_path,
                    sha256,
                })
            }
            Err(err) => fallback_or_err(existing_cached, target_path, id, err),
        }
    }

    /// Refreshes every model currently cached on disk, falling back cleanly to
    /// each cached copy if a refresh fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCache;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(dir.path());
    /// assert!(cache.refresh_cached_models().is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn refresh_cached_models(&self) -> Vec<(ModelId, Result<RefreshOutcome, ModelStoreError>)> {
        let cached_ids: Vec<ModelId> = self
            .specs
            .keys()
            .filter(|id| self.cached_path(id).is_some())
            .cloned()
            .collect();

        cached_ids
            .into_iter()
            .map(|id| {
                let res = self.refresh_model(&id);
                (id, res)
            })
            .collect()
    }

    fn stage_and_install(
        &self,
        spec: &KnownModelSpec,
        target_path: &Path,
        if_none_match: Option<&str>,
    ) -> Result<InstallResult, ModelStoreError> {
        // Stage in the same directory so the final rename stays atomic.
        let nonce = self.temp_counter.fetch_add(1, Ordering::Relaxed);
        let temp_path = self.cache_dir.join(format!(
            ".tmp-{}-{}-{nonce}.part",
            spec.id,
            std::process::id()
        ));

        let staging_file = self
            .storage
            .create_staging(&temp_path)
            .map_err(|err| classify_io_error(temp_path.clone(), err))?;
        let mut hashing = HashingWriter::new(staging_file);

        let transfer = self
            .downloader
            .download_to_writer(&spec.url, if_none_match, &mut hashing);

        let response = match transfer {
            Ok(resp) => resp,
            Err(err) => {
                drop(hashing);
                let _ = fs::remove_file(&temp_path);
                return Err(err);
            }
        };

        let (mut file, sha256, bytes_written) = hashing.finalise_hex();

        match response {
            DownloadResponse::NotModified => {
                drop(file);
                let _ = fs::remove_file(&temp_path);
                Ok(InstallResult::NotModified)
            }
            DownloadResponse::Downloaded { etag, .. } => {
                if bytes_written == 0 {
                    drop(file);
                    let _ = fs::remove_file(&temp_path);
                    return Err(ModelStoreError::EmptyDownload {
                        id: spec.id.to_string(),
                    });
                }

                if let Some(ref expected) = spec.expected_sha256
                    && !expected.eq_ignore_ascii_case(&sha256)
                {
                    drop(file);
                    let _ = fs::remove_file(&temp_path);
                    return Err(ModelStoreError::ChecksumMismatch {
                        id: spec.id.to_string(),
                        expected: expected.clone(),
                        actual: sha256,
                    });
                }

                if let Err(err) = file.finish() {
                    drop(file);
                    let _ = fs::remove_file(&temp_path);
                    return Err(classify_io_error(temp_path, err));
                }
                drop(file);

                if let Err(err) = fs::rename(&temp_path, target_path) {
                    let _ = fs::remove_file(&temp_path);
                    return Err(classify_io_error(target_path.to_path_buf(), err));
                }

                Ok(InstallResult::Installed {
                    etag,
                    sha256,
                    size_bytes: bytes_written,
                })
            }
        }
    }

    fn manifest_path(&self) -> PathBuf {
        self.cache_dir.join("manifest.json")
    }

    fn load_manifest(&self) -> CacheManifest {
        let Ok(raw) = fs::read_to_string(self.manifest_path()) else {
            return CacheManifest::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    fn save_manifest(&self, manifest: &CacheManifest) -> Result<(), ModelStoreError> {
        let payload = serde_json::to_vec_pretty(manifest)?;
        let temp_path = self
            .cache_dir
            .join(format!(".tmp-manifest-{}.json", std::process::id()));
        if let Err(err) = fs::write(&temp_path, payload) {
            let _ = fs::remove_file(&temp_path);
            return Err(classify_io_error(temp_path, err));
        }
        if let Err(err) = fs::rename(&temp_path, self.manifest_path()) {
            let _ = fs::remove_file(&temp_path);
            return Err(classify_io_error(self.manifest_path(), err));
        }
        Ok(())
    }
}

enum InstallResult {
    NotModified,
    Installed {
        etag: Option<String>,
        sha256: String,
        size_bytes: u64,
    },
}

fn fallback_or_err(
    existing_cached: bool,
    target_path: PathBuf,
    id: &ModelId,
    err: ModelStoreError,
) -> Result<RefreshOutcome, ModelStoreError> {
    if existing_cached {
        let warning = err.to_string();
        warn!(
            model = %id,
            cached_path = %target_path.display(),
            reason = %warning,
            "model refresh failed; keeping previously cached version"
        );
        Ok(RefreshOutcome::FallbackToCached {
            path: target_path,
            warning,
        })
    } else {
        Err(err)
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Resolves the default user cache directory for Depth Pro 2 ONNX models.
///
/// Prefers `XDG_CACHE_HOME/dp2/models`, falling back to
/// `HOME/.cache/dp2/models`.
///
/// # Examples
///
/// ```
/// use std::path::{Path, PathBuf};
///
/// use dp2_depth::default_model_cache_dir;
///
/// assert_eq!(
///     default_model_cache_dir(Some(Path::new("/tmp/xdg-cache")), None),
///     Some(PathBuf::from("/tmp/xdg-cache/dp2/models"))
/// );
/// ```
#[must_use]
pub fn default_model_cache_dir(
    xdg_cache_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(cache) = xdg_cache_home
        && !cache.as_os_str().is_empty()
    {
        return Some(cache.join("dp2").join("models"));
    }
    home_dir
        .filter(|h| !h.as_os_str().is_empty())
        .map(|h| h.join(".cache").join("dp2").join("models"))
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{self, Write},
        path::Path,
        sync::{Arc, Mutex},
    };

    use assert_matches::assert_matches;
    use dp2_core::ModelId;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{
        DownloadResponse, KnownModelSpec, ModelCache, ModelDownloader, ModelStoreError,
        OsStagingStorage, RefreshOutcome, StagingFile, StagingStorage,
    };

    fn test_spec(expected_sha256: Option<&str>) -> KnownModelSpec {
        KnownModelSpec {
            id: ModelId::new("s"),
            filename: "depthpro2-s.onnx".into(),
            name: "Depth Pro 2 S".into(),
            size_label: "S (24M)".into(),
            description: "Fast 24M model".into(),
            url: "https://example.invalid/depthpro2-s.onnx".into(),
            expected_sha256: expected_sha256.map(ToOwned::to_owned),
        }
    }

    enum FakeMode {
        Payload { bytes: Vec<u8>, etag: String },
        NotModified,
        Offline,
    }

    struct FakeDownloader {
        mode: Mutex<FakeMode>,
        seen_etags: Mutex<Vec<Option<String>>>,
    }

    impl FakeDownloader {
        fn with_payload(bytes: &[u8], etag: &str) -> Self {
            Self {
                mode: Mutex::new(FakeMode::Payload {
                    bytes: bytes.to_vec(),
                    etag: etag.to_owned(),
                }),
                seen_etags: Mutex::new(Vec::new()),
            }
        }

        fn set_mode(&self, mode: FakeMode) {
            *self
                .mode
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = mode;
        }

        fn seen_etags(&self) -> Vec<Option<String>> {
            self.seen_etags
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        }
    }

    impl ModelDownloader for FakeDownloader {
        fn download_to_writer(
            &self,
            _url: &str,
            if_none_match: Option<&str>,
            writer: &mut dyn Write,
        ) -> Result<DownloadResponse, ModelStoreError> {
            self.seen_etags
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(if_none_match.map(ToOwned::to_owned));

            let guard = self
                .mode
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &*guard {
                FakeMode::NotModified => Ok(DownloadResponse::NotModified),
                FakeMode::Offline => Err(ModelStoreError::Network("network unreachable".into())),
                FakeMode::Payload { bytes, etag } => {
                    writer.write_all(bytes).map_err(|err| {
                        super::classify_io_error(std::path::PathBuf::from("staging"), err)
                    })?;
                    Ok(DownloadResponse::Downloaded {
                        bytes_written: bytes.len() as u64,
                        etag: Some(etag.clone()),
                    })
                }
            }
        }
    }

    struct EnospcAfterBytesStorage {
        limit: Mutex<Option<usize>>,
    }

    impl EnospcAfterBytesStorage {
        fn new(limit: Option<usize>) -> Self {
            Self {
                limit: Mutex::new(limit),
            }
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

    impl Write for LimitedFile {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(ref mut rem) = self.remaining {
                if *rem == 0 {
                    return Err(io::Error::from_raw_os_error(28));
                }
                let allowed = buf.len().min(*rem);
                let written = self.file.write(&buf[..allowed])?;
                *rem -= written;
                if written < buf.len() {
                    return Err(io::Error::from_raw_os_error(28));
                }
                Ok(written)
            } else {
                self.file.write(buf)
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl StagingFile for LimitedFile {
        fn finish(&mut self) -> io::Result<()> {
            self.file.flush()?;
            self.file.sync_all()
        }
    }

    impl StagingStorage for EnospcAfterBytesStorage {
        fn create_staging(&self, path: &Path) -> io::Result<Box<dyn StagingFile>> {
            let limit = *self
                .limit
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let file = fs::File::create(path)?;
            Ok(Box::new(LimitedFile {
                file,
                remaining: limit,
            }))
        }
    }

    fn remaining_part_files(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .expect("read cache dir")
            .flatten()
            .filter_map(|e| {
                let path = e.path();
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
                    .then(|| e.file_name().to_string_lossy().into_owned())
            })
            .collect()
    }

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
        assert_eq!(super::is_disk_full_error(&err), expected);
    }

    #[test]
    fn fresh_download_then_not_modified_and_updated_refresh()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let downloader = Arc::new(FakeDownloader::with_payload(b"model-v1-bytes", "\"v1\""));
        let cache = ModelCache::with_backends(
            dir.path(),
            vec![test_spec(None)],
            downloader.clone(),
            Arc::new(OsStagingStorage),
        );

        let id = ModelId::new("s");
        let path = cache.ensure_model(&id)?;
        assert_eq!(fs::read(&path)?, b"model-v1-bytes");
        assert_eq!(remaining_part_files(dir.path()), Vec::<String>::new());

        // Matching ETag returns UpToDate without rewriting the file.
        downloader.set_mode(FakeMode::NotModified);
        let outcome = cache.refresh_model(&id)?;
        assert_eq!(outcome, RefreshOutcome::UpToDate { path: path.clone() });
        assert_eq!(
            downloader.seen_etags(),
            vec![None, Some("\"v1\"".to_owned())]
        );

        // Updated remote version atomically replaces cached bytes.
        downloader.set_mode(FakeMode::Payload {
            bytes: b"model-v2-upgraded".to_vec(),
            etag: "\"v2\"".into(),
        });
        let updated = cache.refresh_model(&id)?;
        assert_matches!(updated, RefreshOutcome::Updated { .. });
        assert_eq!(fs::read(&path)?, b"model-v2-upgraded");
        assert_eq!(remaining_part_files(dir.path()), Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn enospc_during_refresh_cleans_temp_file_and_falls_back_to_previous_version()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let downloader = Arc::new(FakeDownloader::with_payload(b"good-model-v1", "\"v1\""));
        let storage = Arc::new(EnospcAfterBytesStorage::new(None));
        let cache = ModelCache::with_backends(
            dir.path(),
            vec![test_spec(None)],
            downloader.clone(),
            storage.clone(),
        );

        let id = ModelId::new("s");
        let path = cache.ensure_model(&id)?;
        assert_eq!(fs::read(&path)?, b"good-model-v1");

        // Simulate ENOSPC after writing 5 bytes of a larger v2 payload.
        storage.set_limit(Some(5));
        downloader.set_mode(FakeMode::Payload {
            bytes: b"new-model-v2-much-larger".to_vec(),
            etag: "\"v2\"".into(),
        });

        let outcome = cache.refresh_model(&id)?;
        assert_matches!(
            outcome,
            RefreshOutcome::FallbackToCached { ref path, ref warning }
                if path == &dir.path().join("depthpro2-s.onnx")
                    && warning.contains("insufficient disk space")
        );

        // Previous cached model is completely intact and no .part file leaked.
        assert_eq!(fs::read(&path)?, b"good-model-v1");
        assert_eq!(remaining_part_files(dir.path()), Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn enospc_on_initial_download_returns_disk_full_and_cleans_temp_file()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let downloader = Arc::new(FakeDownloader::with_payload(
            b"initial-model-payload",
            "\"v1\"",
        ));
        let storage = Arc::new(EnospcAfterBytesStorage::new(Some(4)));
        let cache =
            ModelCache::with_backends(dir.path(), vec![test_spec(None)], downloader, storage);

        let err = cache
            .ensure_model(&ModelId::new("s"))
            .expect_err("initial download must fail on ENOSPC");
        assert_matches!(err, ModelStoreError::DiskFull { .. });
        assert_eq!(cache.cached_path(&ModelId::new("s")), None);
        assert_eq!(remaining_part_files(dir.path()), Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn offline_and_corrupt_checksum_refreshes_preserve_cached_model()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let expected = "7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069"; // sha256("Hello World!")
        let downloader = Arc::new(FakeDownloader::with_payload(b"Hello World!", "\"v1\""));
        let cache = ModelCache::with_backends(
            dir.path(),
            vec![test_spec(Some(expected))],
            downloader.clone(),
            Arc::new(OsStagingStorage),
        );

        let id = ModelId::new("s");
        let path = cache.ensure_model(&id)?;
        assert_eq!(fs::read(&path)?, b"Hello World!");

        // Offline refresh falls back cleanly to cached v1.
        downloader.set_mode(FakeMode::Offline);
        let offline = cache.refresh_model(&id)?;
        assert_matches!(
            offline,
            RefreshOutcome::FallbackToCached { ref warning, .. }
                if warning.contains("network unreachable")
        );
        assert_eq!(fs::read(&path)?, b"Hello World!");

        // Corrupt download with wrong checksum is discarded and v1 is
        // preserved.
        downloader.set_mode(FakeMode::Payload {
            bytes: b"corrupted-bytes".to_vec(),
            etag: "\"v2\"".into(),
        });
        let corrupt = cache.refresh_model(&id)?;
        assert_matches!(
            corrupt,
            RefreshOutcome::FallbackToCached { ref warning, .. }
                if warning.contains("checksum mismatch")
        );
        assert_eq!(fs::read(&path)?, b"Hello World!");
        assert_eq!(remaining_part_files(dir.path()), Vec::<String>::new());
        Ok(())
    }
}
