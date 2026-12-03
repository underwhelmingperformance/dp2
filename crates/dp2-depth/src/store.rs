// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    fs::{self, File},
    future::Future,
    io::{self, Read},
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use dp2_core::{ExecutionProvider, ModelId, ModelTier};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tracing::{info, warn};

use crate::{
    CheckEnvironment, Commit, Download, ExecutionProviderPreference, ModelMetadata, ModelSource,
    RemoteError, RemoteFile, RemoteRevision, Sha256Digest, VariantCheck, VariantKind,
    variant::CONVERSION_VERSION,
};

/// A partial download is kept so the next attempt can resume it. One that
/// nothing has resumed for this long is removed.
const STALE_STAGING_AGE: Duration = Duration::from_hours(7 * 24);

/// Prefix and suffix of the temporary files that downloads write into the
/// cache directory before renaming them into place. A download's file is
/// named `<prefix><model>@<commit><suffix>`, so an attempt to download the
/// same revision finds the file and resumes it.
const STAGING_PREFIX: &str = ".tmp-";
const STAGING_SUFFIX: &str = ".part";

/// Local filename and remote source of a known Depth Pro 2 model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownModelSpec {
    /// Stable model identifier (for example `"s"`, `"s-stream4"`, or `"b"`).
    pub id: ModelId,
    /// Filename stored inside the local model cache directory.
    pub filename: String,
    /// Human-readable display name.
    pub name: String,
    /// Approximate parameter count (for example `"24M"`).
    pub size_label: String,
    /// Size tier of the model.
    pub tier: ModelTier,
    /// Whether the model keeps temporal state between frames.
    pub streaming: bool,
    /// Short description of speed and quality trade-offs.
    pub description: String,
    /// File in a Hugging Face repository that provides the ONNX graph.
    pub remote: RemoteFile,
    /// The revision that the cache downloads when it has no file and no
    /// locked revision for the model. A refresh moves the model to the
    /// newest revision and locks that. Without a pinned revision, every
    /// download takes the newest revision.
    pub pinned: Option<RemoteRevision>,
}

impl KnownModelSpec {
    /// Returns what the model is, for the catalogue.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::builtin_model_specs;
    ///
    /// let spec = &builtin_model_specs()[0];
    /// assert_eq!(spec.metadata().id, spec.id);
    /// ```
    #[must_use]
    pub fn metadata(&self) -> ModelMetadata {
        ModelMetadata {
            id: self.id.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            size_label: self.size_label.clone(),
            tier: self.tier,
            streaming: self.streaming,
        }
    }
}

/// Returns the built-in list of downloadable Depth Pro 2 ONNX models.
///
/// # Examples
///
/// ```
/// use dp2_depth::builtin_model_specs;
///
/// let ids: Vec<String> = builtin_model_specs()
///     .into_iter()
///     .map(|s| s.id.to_string())
///     .collect();
/// assert_eq!(ids, ["s", "s-stream4", "b", "b-stream4"]);
/// ```
#[must_use]
pub fn builtin_model_specs() -> Vec<KnownModelSpec> {
    const SMALL_COMMIT: &str = "feb41e6075fd295590ea47619c039aef59cfb929";
    const BASE_COMMIT: &str = "ff8dceef904da6e026011760bc162bede72bbf61";
    let spec = |id: &str,
                tier: ModelTier,
                streaming: bool,
                repository: &str,
                path: &str,
                description: &str,
                (commit, sha256, size): (&str, &str, u64)| {
        let (letter, size_label) = match tier {
            ModelTier::Base => ("B", "97M"),
            _ => ("S", "24M"),
        };
        let pinned = match (commit.parse(), sha256.parse()) {
            (Ok(commit), Ok(sha256)) => Some(RemoteRevision {
                commit,
                sha256,
                size,
            }),
            _ => None,
        };
        let suffix = if streaming { " (Streaming)" } else { "" };
        KnownModelSpec {
            id: ModelId::new(id),
            filename: format!("depthpro2-{id}.onnx"),
            name: format!("Depth Pro 2 {letter}{suffix}"),
            size_label: size_label.into(),
            tier,
            streaming,
            description: description.into(),
            remote: RemoteFile {
                repository: repository.into(),
                path: path.into(),
            },
            pinned,
        }
    };
    vec![
        spec(
            "s",
            ModelTier::Small,
            false,
            "christianengel/DepthPro2-S-ONNX",
            "onnx/model.onnx",
            "Fast 24M-parameter Depth Pro 2 model",
            (
                SMALL_COMMIT,
                "862865578e43f5b212f003400f61ce6a18ebef40e3fe1961b2c47e41cc0f5f2f",
                98_538_392,
            ),
        ),
        spec(
            "s-stream4",
            ModelTier::Small,
            true,
            "christianengel/DepthPro2-S-ONNX",
            "onnx/model_stream4.onnx",
            "Temporally consistent streaming 24M Depth Pro 2 model",
            (
                SMALL_COMMIT,
                "9228dff05c888754dd24c67487ecd90ce3b2f8587119b9fe6723d012351e4e45",
                97_931_001,
            ),
        ),
        spec(
            "b",
            ModelTier::Base,
            false,
            "christianengel/DepthPro2-B-ONNX",
            "onnx/model.onnx",
            "Balanced 97M-parameter Depth Pro 2 model",
            (
                BASE_COMMIT,
                "3a0bf250d0ab755c69a3340313b63bfc2685f33b7908477e11f0899811a09e49",
                387_313_356,
            ),
        ),
        spec(
            "b-stream4",
            ModelTier::Base,
            true,
            "christianengel/DepthPro2-B-ONNX",
            "onnx/model_stream4.onnx",
            "Temporally consistent streaming 97M Depth Pro 2 model",
            (
                BASE_COMMIT,
                "009a438f550652fb4c6263c0f15f46d8880562283597bfe8f5756da7b229a8e7",
                386_705_965,
            ),
        ),
    ]
}

/// Errors produced by [`ModelCache`].
#[derive(Debug, Error)]
pub enum ModelStoreError {
    /// Requested model identifier is not present in the store's known specs.
    #[error("unknown downloadable Depth Pro 2 model '{0}'")]
    UnknownModel(ModelId),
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
    /// The cache's filesystem does not have room for the download.
    #[error(
        "not enough disk space for model '{id}' in '{}': needs {needed} bytes, {available} available",
        path.display()
    )]
    InsufficientSpace {
        /// Identifier of the model.
        id: ModelId,
        /// The cache directory.
        path: PathBuf,
        /// Bytes still to download.
        needed: u64,
        /// Bytes available on the filesystem.
        available: u64,
    },
    /// Another process is downloading the model.
    #[error("another process is downloading model '{id}'")]
    Locked {
        /// Identifier of the model.
        id: ModelId,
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
    /// Resolving or downloading the remote file failed.
    #[error(transparent)]
    Remote(#[from] RemoteError),
    /// The cache has no record of the model, so it cannot record a variant of
    /// it.
    #[error("the cache has no record of model '{0}'")]
    NotRecorded(ModelId),
    /// The remote server reported a zero-byte model file.
    #[error("remote model '{id}' is empty")]
    EmptyDownload {
        /// Identifier of the model.
        id: ModelId,
    },
    /// The downloaded byte count did not match the size reported by the server.
    #[error("downloaded {actual} bytes for model '{id}', expected {expected}")]
    SizeMismatch {
        /// Identifier of the model.
        id: ModelId,
        /// Size reported by the server.
        expected: u64,
        /// Bytes received.
        actual: u64,
    },
    /// The downloaded bytes did not match the SHA-256 reported by the server.
    #[error("checksum mismatch for model '{id}': expected {expected}, got {actual}")]
    ChecksumMismatch {
        /// Identifier of the model.
        id: ModelId,
        /// SHA-256 reported by the server.
        expected: Sha256Digest,
        /// SHA-256 of the received bytes.
        actual: Sha256Digest,
    },
    /// Failed to serialise the local cache manifest.
    #[error("invalid model cache manifest: {0}")]
    Manifest(#[from] serde_json::Error),
}

/// Returns `true` when `err` indicates that the destination filesystem ran out
/// of space or that a disk quota was exceeded. The standard library maps
/// `ENOSPC` to [`io::ErrorKind::StorageFull`] and `EDQUOT` to
/// [`io::ErrorKind::QuotaExceeded`] on every Unix platform.
#[must_use]
pub(crate) fn is_disk_full_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    )
}

fn classify_io_error(path: &Path, source: io::Error) -> ModelStoreError {
    let path = path.to_path_buf();
    if is_disk_full_error(&source) {
        ModelStoreError::DiskFull { path, source }
    } else {
        ModelStoreError::Io { path, source }
    }
}

/// Reports download progress as `(received_bytes, total_bytes)`.
pub type ProgressFn<'a> = &'a (dyn Fn(u64, u64) + Send + Sync);

/// Dependency-injection port for the staging files of downloads and the space
/// available for them.
///
/// The default [`OsStagingStorage`] opens a real temporary file beside the
/// destination so the final rename is atomic. Tests can inject a custom
/// implementation that fails mid-write with `ENOSPC` or reports little free
/// space.
pub trait StagingStorage: Send + Sync {
    /// Opens a writable staging file at `path` and locks it for this process
    /// until it is closed. `mode` says whether writes go after the existing
    /// contents or the file starts empty.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the staging file cannot be opened, with
    /// [`io::ErrorKind::WouldBlock`] if another process has it locked.
    fn open_staging(&self, path: &Path, mode: StagingMode) -> io::Result<Box<dyn StagingFile>>;

    /// Returns the bytes that an unprivileged process can still write to the
    /// filesystem containing `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the filesystem cannot be queried.
    fn available_space(&self, dir: &Path) -> io::Result<u64>;
}

/// Writable temporary file that is flushed and synced before the atomic
/// rename.
pub trait StagingFile: AsyncWrite + Send + Unpin {
    /// Flushes buffered bytes and synchronises them to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if flushing or syncing fails (for example
    /// `ENOSPC`).
    fn finish(&mut self) -> Pin<Box<dyn Future<Output = io::Result<()>> + Send + '_>>;
}

impl StagingFile for tokio::fs::File {
    fn finish(&mut self) -> Pin<Box<dyn Future<Output = io::Result<()>> + Send + '_>> {
        Box::pin(async move {
            self.flush().await?;
            self.sync_all().await
        })
    }
}

/// How [`StagingStorage::open_staging`] treats an existing staging file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingMode {
    /// Keep the contents and write after them, to resume a download.
    Resume,
    /// Start from an empty file.
    Truncate,
}

/// The name of a partial download in the cache directory:
/// `.tmp-ID@COMMIT.part`. The commit ties the bytes to one revision, because
/// resuming with another revision's bytes would corrupt the file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PartialFile {
    id: ModelId,
    commit: Commit,
}

impl PartialFile {
    fn file_name(&self) -> String {
        format!(
            "{STAGING_PREFIX}{}@{}{STAGING_SUFFIX}",
            self.id, self.commit
        )
    }

    /// Parses a file name, or returns `None` for any other staging file, such
    /// as the manifest's.
    fn parse(name: &str) -> Option<Self> {
        let inner = name
            .strip_prefix(STAGING_PREFIX)?
            .strip_suffix(STAGING_SUFFIX)?;
        let (id, commit) = inner.rsplit_once('@')?;
        Some(Self {
            id: ModelId::new(id),
            commit: commit.parse().ok()?,
        })
    }
}

/// Default filesystem-backed [`StagingStorage`].
#[derive(Debug, Default, Clone, Copy)]
pub struct OsStagingStorage;

impl StagingStorage for OsStagingStorage {
    fn open_staging(&self, path: &Path, mode: StagingMode) -> io::Result<Box<dyn StagingFile>> {
        let append = mode == StagingMode::Resume;
        let file = File::options()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(path)?;
        rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)?;
        Ok(Box::new(tokio::fs::File::from_std(file)))
    }

    fn available_space(&self, dir: &Path) -> io::Result<u64> {
        let stats = rustix::fs::statvfs(dir)?;
        Ok(stats.f_bavail.saturating_mul(stats.f_frsize))
    }
}

/// Removes the manifest's temporary file when dropped unless
/// [`StagingGuard::keep`] was called, so a failed manifest write leaves no
/// file behind.
struct StagingGuard {
    path: Option<PathBuf>,
}

impl StagingGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn keep(mut self) {
        self.path = None;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Outcome of refreshing a single cached or downloadable Depth Pro 2 model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// A new or updated model file was downloaded, verified and atomically
    /// installed.
    Updated {
        /// Local filesystem path to the installed model.
        path: PathBuf,
        /// SHA-256 digest of the installed file.
        sha256: Sha256Digest,
    },
    /// The cached file already matches the remote SHA-256.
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

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct CacheManifest {
    models: BTreeMap<ModelId, CachedModelMetadata>,
    /// The revision that a refresh installed for each model. A later
    /// download of the model takes this revision, also after the model's
    /// file has been removed.
    #[serde(default)]
    locked: BTreeMap<ModelId, LockedRevision>,
    #[serde(default)]
    variants: BTreeMap<ModelId, Vec<CachedVariant>>,
    #[serde(default)]
    variant_rejections: BTreeMap<ModelId, Vec<CachedRejection>>,
}

/// A [`RemoteRevision`] as the manifest records it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LockedRevision {
    commit: Commit,
    sha256: Sha256Digest,
    size_bytes: u64,
}

impl From<&RemoteRevision> for LockedRevision {
    fn from(revision: &RemoteRevision) -> Self {
        Self {
            commit: revision.commit.clone(),
            sha256: revision.sha256,
            size_bytes: revision.size,
        }
    }
}

impl From<LockedRevision> for RemoteRevision {
    fn from(locked: LockedRevision) -> Self {
        Self {
            commit: locked.commit,
            sha256: locked.sha256,
            size: locked.size_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CachedRejection {
    #[serde(default)]
    measured_retry: bool,
    kind: VariantKind,
    source_sha256: Sha256Digest,
    conversion: u32,
    provider: ExecutionProvider,
    environment: CheckEnvironment,
    check: VariantCheck,
}

/// A variant of a model, recorded once its file is complete.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CachedVariant {
    kind: VariantKind,
    filename: String,
    /// The SHA-256 of the model file that the variant came from.
    source_sha256: Sha256Digest,
    /// The [`CONVERSION_VERSION`] that made the variant.
    conversion: u32,
    single_precision: Vec<String>,
    /// The execution providers on which the variant passed its check, each
    /// with the software that the check ran on.
    #[serde(default)]
    passed_on: Vec<(ExecutionProvider, CheckEnvironment)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CachedModelMetadata {
    filename: String,
    sha256: Sha256Digest,
    size_bytes: u64,
    #[serde(default)]
    commit: Option<Commit>,
    updated_unix_secs: u64,
}

/// Which revision of a model the cache obtains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Revision {
    /// The revision that the manifest has locked, or else the pinned
    /// revision of the model's specification, or else the newest.
    Locked,
    /// The newest revision in the repository, which the manifest then locks.
    Newest,
}

/// Atomic local cache and safe refresher for Depth Pro 2 ONNX models.
///
/// Downloads are staged into `.part` files inside the same cache directory so
/// the final `rename` stays atomic. Before a download is installed, its size
/// and SHA-256 are compared with the values reported by the remote source. A
/// download that fails because of `ENOSPC` or network loss keeps its partial
/// file, and the next attempt for the same revision resumes it. A download
/// whose bytes do not match is removed. In both cases any previously
/// downloaded version remains intact.
///
/// `manifest.json` records the SHA-256 and size of each installed file. A
/// refresh compares the recorded SHA-256 with the remote one and downloads
/// only when they differ.
pub struct ModelCache<S> {
    cache_dir: PathBuf,
    specs: BTreeMap<ModelId, KnownModelSpec>,
    source: S,
    storage: Arc<dyn StagingStorage>,
    /// Serialises the downloads and refreshes of this process.
    lock: tokio::sync::Mutex<()>,
    manifest_lock: std::sync::Mutex<()>,
}

impl<S> ModelCache<S> {
    /// Creates a model cache in `cache_dir` for `specs`, downloading from
    /// `source` and staging through `storage`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(cache.cache_dir(), dir.path());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(
        cache_dir: impl Into<PathBuf>,
        specs: Vec<KnownModelSpec>,
        source: S,
        storage: Arc<dyn StagingStorage>,
    ) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            specs: specs.into_iter().map(|s| (s.id.clone(), s)).collect(),
            source,
            storage,
            lock: tokio::sync::Mutex::new(()),
            manifest_lock: std::sync::Mutex::new(()),
        }
    }

    /// Returns the local cache directory path.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage};
    ///
    /// let cache = ModelCache::new(
    ///     "/tmp/dp2-models",
    ///     Vec::new(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(cache.cache_dir(), Path::new("/tmp/dp2-models"));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Returns the specifications of the models that this cache can download.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let cache = ModelCache::new(
    ///     "/tmp/dp2-models",
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(cache.known_specs().count(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn known_specs(&self) -> impl Iterator<Item = &KnownModelSpec> {
        self.specs.values()
    }

    /// Returns the path of the cache file for model `id`, whether or not the
    /// file exists yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_core::ModelId;
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let cache = ModelCache::new(
    ///     "/tmp/dp2-models",
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(
    ///     cache.model_path(&ModelId::new("s")).as_deref(),
    ///     Some(Path::new("/tmp/dp2-models/depthpro2-s.onnx"))
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn model_path(&self, id: &ModelId) -> Option<PathBuf> {
        let spec = self.specs.get(id)?;
        Some(self.cache_dir.join(&spec.filename))
    }

    /// Returns the cached file for `id` if it exists, is non-empty, and has
    /// the size recorded in the manifest when there is a manifest entry.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::ModelId;
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(cache.cached_path(&ModelId::new("s")), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn cached_path(&self, id: &ModelId) -> Option<PathBuf> {
        let target = self.model_path(id)?;
        let meta = fs::metadata(&target).ok()?;
        if !meta.is_file() || meta.len() == 0 {
            return None;
        }
        let recorded_size = self
            .load_manifest()
            .models
            .get(id)
            .map(|entry| entry.size_bytes);
        if recorded_size.is_some_and(|size| size != meta.len()) {
            return None;
        }
        Some(target)
    }

    pub(crate) fn matches_pinned_revision(&self, model: &ModelId) -> bool {
        let Some(pinned) = self.specs.get(model).and_then(|spec| spec.pinned.as_ref()) else {
            return false;
        };
        self.load_manifest()
            .models
            .get(model)
            .is_some_and(|entry| (entry.sha256, entry.size_bytes) == (pinned.sha256, pinned.size))
    }

    /// Removes the downloaded file of `id`, its manifest entry and any
    /// partial download of it.
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError::UnknownModel`] for a model that the cache
    /// does not know, or [`ModelStoreError::Io`] if a file cannot be removed.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::ModelId;
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("depthpro2-s.onnx"), b"weights")?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// cache.remove_model(&ModelId::new("s"))?;
    /// assert_eq!(cache.cached_path(&ModelId::new("s")), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn remove_model(&self, id: &ModelId) -> Result<(), ModelStoreError> {
        let spec = self
            .specs
            .get(id)
            .ok_or_else(|| ModelStoreError::UnknownModel(id.clone()))?;
        let target = self.cache_dir.join(&spec.filename);
        match fs::remove_file(&target) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(classify_io_error(&target, err)),
        }
        self.update_manifest(|manifest| {
            let variants = manifest.variants.remove(id).unwrap_or_default();
            let had_variants = !variants.is_empty();
            self.remove_variant_files(variants, |_| false);
            let had_rejections = manifest.variant_rejections.remove(id).is_some();
            manifest.models.remove(id).is_some() || had_variants || had_rejections
        })?;
        self.remove_partials(spec, None);
        info!(model = %id, path = %target.display(), "removed Depth Pro 2 model from cache");
        Ok(())
    }

    /// The file name of `id`'s variant of `kind`, beside the model's file.
    fn variant_filename(&self, id: &ModelId, kind: VariantKind) -> Option<String> {
        let spec = self.specs.get(id)?;
        let stem = spec
            .filename
            .strip_suffix(".onnx")
            .unwrap_or(&spec.filename);
        Some(format!("{stem}.{}.onnx", kind.file_suffix()))
    }

    /// The file that a variant of `kind` of `id` is written to while it is
    /// made. [`ModelCache::install_variant`] moves it into place.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{path::Path, sync::Arc};
    ///
    /// use dp2_core::{ExecutionProvider, ModelId};
    /// use dp2_depth::{
    ///     CheckEnvironment, HfModelSource, ModelCache, OsStagingStorage, VariantKind,
    ///     builtin_model_specs,
    /// };
    ///
    /// let cache = ModelCache::new(
    ///     "/tmp/dp2-models",
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert_eq!(
    ///     cache
    ///         .variant_staging_path(&ModelId::new("s"), VariantKind::HalfPrecision)
    ///         .as_deref(),
    ///     Some(Path::new(
    ///         "/tmp/dp2-models/.variant-depthpro2-s.fp16.onnx.part"
    ///     ))
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn variant_staging_path(&self, id: &ModelId, kind: VariantKind) -> Option<PathBuf> {
        let filename = self.variant_filename(id, kind)?;
        Some(self.cache_dir.join(format!(".variant-{filename}.part")))
    }

    /// Moves the variant of `kind` that was written to
    /// [`ModelCache::variant_staging_path`] into place, and records it for
    /// the model's current file with the nodes that it keeps in
    /// `single_precision`, and the provider and software on which it passed
    /// its check.
    /// Returns the variant's path.
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError::UnknownModel`] for a model that the cache
    /// does not know, [`ModelStoreError::NotRecorded`] for a model that the
    /// manifest does not list, and [`ModelStoreError::Io`] if the file cannot
    /// be moved.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{ExecutionProvider, ModelId};
    /// use dp2_depth::{
    ///     CheckEnvironment, HfModelSource, ModelCache, OsStagingStorage, VariantKind,
    ///     builtin_model_specs,
    /// };
    ///
    /// let cache = ModelCache::new(
    ///     "/tmp/dp2-models",
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// let path = cache.install_variant(
    ///     &ModelId::new("s"),
    ///     VariantKind::HalfPrecision,
    ///     &["node_MatMul_250".to_owned()],
    ///     ExecutionProvider::Migraphx,
    ///     &CheckEnvironment("ort 1.29, driver 3".to_owned()),
    /// )?;
    /// println!("{}", path.display());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn install_variant(
        &self,
        id: &ModelId,
        kind: VariantKind,
        single_precision: &[String],
        passed_on: ExecutionProvider,
        environment: &CheckEnvironment,
    ) -> Result<PathBuf, ModelStoreError> {
        let filename = self
            .variant_filename(id, kind)
            .ok_or_else(|| ModelStoreError::UnknownModel(id.clone()))?;
        let staging = self.cache_dir.join(format!(".variant-{filename}.part"));
        let filename = format!(
            "{}.{}.onnx",
            filename.trim_end_matches(".onnx"),
            ExecutionProviderPreference::from(passed_on).as_str()
        );
        let target = self.cache_dir.join(&filename);
        let source_sha256 = self
            .load_manifest()
            .models
            .get(id)
            .map(|entry| entry.sha256)
            .ok_or_else(|| ModelStoreError::NotRecorded(id.clone()))?;
        fs::rename(&staging, &target).map_err(|err| classify_io_error(&target, err))?;
        let variant = CachedVariant {
            kind,
            filename,
            source_sha256,
            conversion: CONVERSION_VERSION,
            single_precision: single_precision.to_vec(),
            passed_on: vec![(passed_on, environment.clone())],
        };
        self.update_manifest(|manifest| {
            let variants = manifest.variants.entry(id.clone()).or_default();
            variants.retain(|existing| existing.filename != variant.filename);
            variants.push(variant);
            true
        })?;
        info!(model = %id, path = %target.display(), "installed a model variant");
        Ok(target)
    }

    pub(crate) fn has_variant_for(
        &self,
        id: &ModelId,
        kind: VariantKind,
        provider: ExecutionProvider,
    ) -> bool {
        self.variant_path(id, kind, provider, None).is_some()
    }

    /// The path of `id`'s variant of `kind` for `provider`, when the cache has
    /// one that the current conversion made from the model's current file and
    /// that passed its check on `provider` with the software in `environment`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{ExecutionProvider, ModelId};
    /// use dp2_depth::{
    ///     CheckEnvironment, HfModelSource, ModelCache, OsStagingStorage, VariantKind,
    ///     builtin_model_specs,
    /// };
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// let model = ModelId::new("s");
    /// assert_eq!(
    ///     cache.variant(
    ///         &model,
    ///         VariantKind::HalfPrecision,
    ///         ExecutionProvider::Migraphx,
    ///         &CheckEnvironment("ort 1.29, driver 3".to_owned())
    ///     ),
    ///     None
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn variant(
        &self,
        id: &ModelId,
        kind: VariantKind,
        provider: ExecutionProvider,
        environment: &CheckEnvironment,
    ) -> Option<PathBuf> {
        self.variant_path(id, kind, provider, Some(environment))
    }

    fn variant_path(
        &self,
        id: &ModelId,
        kind: VariantKind,
        provider: ExecutionProvider,
        environment: Option<&CheckEnvironment>,
    ) -> Option<PathBuf> {
        let manifest = self.load_manifest();
        let source = manifest.models.get(id)?;
        manifest.variants.get(id)?.iter().rev().find_map(|variant| {
            let path = self.cache_dir.join(&variant.filename);
            (variant.kind == kind
                && variant.source_sha256 == source.sha256
                && variant.conversion == CONVERSION_VERSION
                && variant.passed_on.iter().any(|(passed, checked)| {
                    *passed == provider
                        && environment.is_none_or(|environment| checked == environment)
                })
                && path.is_file())
            .then_some(path)
        })
    }

    pub(crate) fn variant_rejection(
        &self,
        id: &ModelId,
        kind: VariantKind,
        provider: ExecutionProvider,
        environment: &CheckEnvironment,
    ) -> Option<VariantCheck> {
        let manifest = self.load_manifest();
        let source = manifest.models.get(id)?;
        manifest
            .variant_rejections
            .get(id)?
            .iter()
            .find_map(|rejection| {
                (rejection.kind == kind
                    && rejection.source_sha256 == source.sha256
                    && rejection.conversion == CONVERSION_VERSION
                    && rejection.provider == provider
                    && (rejection.measured_retry
                        || matches!(rejection.check, VariantCheck::TooSlow { .. }))
                    && &rejection.environment == environment)
                    .then_some(rejection.check)
            })
    }

    pub(crate) fn reject_variant(
        &self,
        id: &ModelId,
        kind: VariantKind,
        provider: ExecutionProvider,
        environment: &CheckEnvironment,
        check: VariantCheck,
    ) -> Result<(), ModelStoreError> {
        let source_sha256 = self
            .load_manifest()
            .models
            .get(id)
            .map(|entry| entry.sha256)
            .ok_or_else(|| ModelStoreError::NotRecorded(id.clone()))?;
        self.update_manifest(|manifest| {
            let rejections = manifest.variant_rejections.entry(id.clone()).or_default();
            rejections.retain(|rejection| rejection.kind != kind || rejection.provider != provider);
            rejections.push(CachedRejection {
                measured_retry: true,
                kind,
                source_sha256,
                conversion: CONVERSION_VERSION,
                provider,
                environment: environment.clone(),
                check,
            });
            true
        })
    }

    /// Removes the files of the variants that `keep` rejects, and returns the
    /// variants that remain.
    fn remove_variant_files(
        &self,
        variants: Vec<CachedVariant>,
        keep: impl Fn(&CachedVariant) -> bool,
    ) -> Vec<CachedVariant> {
        let (kept, removed): (Vec<_>, Vec<_>) = variants.into_iter().partition(|v| keep(v));
        for variant in removed {
            let path = self.cache_dir.join(&variant.filename);
            match fs::remove_file(&path) {
                Ok(()) => info!(path = %path.display(), "removed a model variant"),
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "could not remove a model variant");
                }
            }
        }
        kept
    }

    /// Records `entry` as the current file of `id` in `manifest`, and removes
    /// the variants that came from another file.
    fn record_model(&self, manifest: &mut CacheManifest, id: &ModelId, entry: CachedModelMetadata) {
        if let Some(rejections) = manifest.variant_rejections.get_mut(id) {
            rejections.retain(|rejection| rejection.source_sha256 == entry.sha256);
            if rejections.is_empty() {
                manifest.variant_rejections.remove(id);
            }
        }
        if let Some(variants) = manifest.variants.remove(id) {
            let kept = self
                .remove_variant_files(variants, |variant| variant.source_sha256 == entry.sha256);
            if !kept.is_empty() {
                manifest.variants.insert(id.clone(), kept);
            }
        }
        manifest.models.insert(id.clone(), entry);
    }

    /// Returns whether a partial download of `id` is in the cache.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::ModelId;
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join(".tmp-s@abc.part"), b"part")?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// assert!(cache.has_partial(&ModelId::new("s")));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn has_partial(&self, id: &ModelId) -> bool {
        fs::read_dir(&self.cache_dir).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                PartialFile::parse(&entry.file_name().to_string_lossy())
                    .is_some_and(|partial| partial.id == *id)
            })
        })
    }

    /// Reads the manifest, applies `change`, and writes the manifest back if
    /// `change` returns `true`. The manifest lock makes the read and the write
    /// one step, so a download and a removal cannot lose each other's entry.
    fn update_manifest(
        &self,
        change: impl FnOnce(&mut CacheManifest) -> bool,
    ) -> Result<(), ModelStoreError> {
        let _guard = self
            .manifest_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut manifest = self.load_manifest_for_update();
        if change(&mut manifest) {
            self.save_manifest(&manifest)?;
        }
        Ok(())
    }

    /// Reads the manifest before an update. An update replaces the file, so
    /// a manifest that cannot be parsed is first copied to
    /// `manifest.json.unreadable`, where its records can still be recovered.
    fn load_manifest_for_update(&self) -> CacheManifest {
        let path = self.manifest_path();
        let Ok(raw) = fs::read_to_string(&path) else {
            return CacheManifest::default();
        };
        serde_json::from_str(&raw).unwrap_or_else(|err| {
            let kept = path.with_extension("json.unreadable");
            warn!(
                manifest = %path.display(),
                kept = %kept.display(),
                error = %err,
                "the model cache's manifest cannot be read, so the cache starts a new one"
            );
            if let Err(err) = fs::copy(&path, &kept) {
                warn!(error = %err, "could not keep a copy of the unreadable manifest");
            }
            CacheManifest::default()
        })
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
        let temp_path = self.cache_dir.join(format!(
            "{STAGING_PREFIX}manifest-{}{STAGING_SUFFIX}",
            std::process::id()
        ));
        let guard = StagingGuard::new(temp_path.clone());
        fs::write(&temp_path, payload).map_err(|err| classify_io_error(&temp_path, err))?;
        fs::rename(&temp_path, self.manifest_path())
            .map_err(|err| classify_io_error(&self.manifest_path(), err))?;
        guard.keep();
        Ok(())
    }

    /// Removes the partial downloads of `spec` except `keep`. A partial
    /// download of an earlier revision can no longer be resumed.
    fn remove_partials(&self, spec: &KnownModelSpec, keep: Option<&Path>) {
        let Ok(entries) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        for entry in entries.flatten() {
            let is_this_model = PartialFile::parse(&entry.file_name().to_string_lossy())
                .is_some_and(|partial| partial.id == spec.id);
            if is_this_model && Some(entry.path().as_path()) != keep {
                remove_partial(&entry.path());
            }
        }
    }

    /// Removes staging files that nothing has resumed or written for
    /// [`STALE_STAGING_AGE`].
    fn remove_stale_staging_files(&self) {
        let Ok(entries) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let now = SystemTime::now();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !(name.starts_with(STAGING_PREFIX) && name.ends_with(STAGING_SUFFIX)) {
                continue;
            }
            let stale = entry
                .metadata()
                .and_then(|meta| meta.modified())
                .is_ok_and(|modified| {
                    now.duration_since(modified)
                        .is_ok_and(|age| age >= STALE_STAGING_AGE)
                });
            if stale && fs::remove_file(entry.path()).is_ok() {
                info!(path = %entry.path().display(), "removed stale model download");
            }
        }
    }
}

impl<S: ModelSource> ModelCache<S> {
    /// Returns the cached file for `id`, downloading it first if it is not
    /// cached.
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError`] if `id` is unknown or the download fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::ModelId;
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage, builtin_model_specs};
    ///
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("depthpro2-s.onnx"), b"cached-model")?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     builtin_model_specs(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// let path = cache.ensure_model(&ModelId::new("s"), &|_, _| {}).await?;
    /// assert_eq!(path, dir.path().join("depthpro2-s.onnx"));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn ensure_model(
        &self,
        id: &ModelId,
        progress: ProgressFn<'_>,
    ) -> Result<PathBuf, ModelStoreError> {
        if let Some(existing) = self.cached_path(id) {
            return Ok(existing);
        }
        let outcome = self.obtain(id, Revision::Locked, progress).await?;
        Ok(outcome.path().to_path_buf())
    }

    /// Brings the cached file for `id` up to date with its remote source.
    ///
    /// The method resolves the remote revision first. When the cached file's
    /// SHA-256 matches, it returns [`RefreshOutcome::UpToDate`] without
    /// downloading. Otherwise it downloads and verifies the new file. If any
    /// step fails while a cached file exists, the cached file is kept and the
    /// method returns [`RefreshOutcome::FallbackToCached`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelStoreError`] if `id` is unknown, or if the refresh fails
    /// and no cached file exists.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::ModelId;
    /// use dp2_depth::{HfModelSource, ModelCache, OsStagingStorage};
    ///
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let dir = tempfile::tempdir()?;
    /// let cache = ModelCache::new(
    ///     dir.path(),
    ///     Vec::new(),
    ///     HfModelSource::new()?,
    ///     Arc::new(OsStagingStorage),
    /// );
    /// let result = cache.refresh_model(&ModelId::new("s"), &|_, _| {}).await;
    /// assert!(result.is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn refresh_model(
        &self,
        id: &ModelId,
        progress: ProgressFn<'_>,
    ) -> Result<RefreshOutcome, ModelStoreError> {
        self.obtain(id, Revision::Newest, progress).await
    }

    /// Brings the cached file for `id` to the `wanted` revision, as
    /// [`ModelCache::refresh_model`] describes.
    async fn obtain(
        &self,
        id: &ModelId,
        wanted: Revision,
        progress: ProgressFn<'_>,
    ) -> Result<RefreshOutcome, ModelStoreError> {
        let _guard = self.lock.lock().await;

        let spec = self
            .specs
            .get(id)
            .ok_or_else(|| ModelStoreError::UnknownModel(id.clone()))?
            .clone();
        let target_path = self.cache_dir.join(&spec.filename);
        let existing = self.cached_path(id).is_some();

        let attempt = self
            .try_refresh(&spec, &target_path, existing, wanted, progress)
            .await;
        match attempt {
            Ok(outcome) => Ok(outcome),
            Err(err) if existing => {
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
            }
            Err(err) => Err(err),
        }
    }

    async fn try_refresh(
        &self,
        spec: &KnownModelSpec,
        target_path: &Path,
        existing: bool,
        wanted: Revision,
        progress: ProgressFn<'_>,
    ) -> Result<RefreshOutcome, ModelStoreError> {
        fs::create_dir_all(&self.cache_dir)
            .map_err(|err| classify_io_error(&self.cache_dir, err))?;
        self.remove_stale_staging_files();

        let locked = match wanted {
            Revision::Newest => None,
            Revision::Locked => self
                .load_manifest()
                .locked
                .remove(&spec.id)
                .map(RemoteRevision::from)
                .or_else(|| spec.pinned.clone()),
        };
        let revision = match locked {
            Some(revision) => revision,
            None => self.source.resolve(&spec.remote).await?,
        };

        if existing {
            let manifest = self.load_manifest();
            let local = self
                .local_metadata(spec, target_path, &manifest, &revision)
                .await?;
            let up_to_date = local.sha256 == revision.sha256;
            self.update_manifest(|manifest| {
                let changed = manifest.models.get(&spec.id) != Some(&local);
                self.record_model(manifest, &spec.id, local);
                changed
            })?;
            if up_to_date {
                return Ok(RefreshOutcome::UpToDate {
                    path: target_path.to_path_buf(),
                });
            }
        }

        self.download(spec, &revision, target_path, progress)
            .await?;
        let entry = CachedModelMetadata {
            filename: spec.filename.clone(),
            sha256: revision.sha256,
            size_bytes: revision.size,
            commit: Some(revision.commit.clone()),
            updated_unix_secs: unix_now_secs(),
        };
        if let Err(err) = self.update_manifest(|manifest| {
            self.record_model(manifest, &spec.id, entry);
            if wanted == Revision::Newest {
                manifest
                    .locked
                    .insert(spec.id.clone(), LockedRevision::from(&revision));
            }
            true
        }) {
            warn!(model = %spec.id, error = %err, "failed to persist model cache manifest");
        }
        info!(
            model = %spec.id,
            path = %target_path.display(),
            size_bytes = revision.size,
            commit = %revision.commit,
            "installed Depth Pro 2 model into cache"
        );
        Ok(RefreshOutcome::Updated {
            path: target_path.to_path_buf(),
            sha256: revision.sha256,
        })
    }

    /// Returns the manifest entry for a cached file. When the manifest has no
    /// entry, for example because the file was copied into the cache by hand,
    /// the file is hashed instead.
    async fn local_metadata(
        &self,
        spec: &KnownModelSpec,
        target_path: &Path,
        manifest: &CacheManifest,
        revision: &RemoteRevision,
    ) -> Result<CachedModelMetadata, ModelStoreError> {
        if let Some(entry) = manifest.models.get(&spec.id) {
            return Ok(entry.clone());
        }
        let path = target_path.to_path_buf();
        let (sha256, size_bytes) = tokio::task::spawn_blocking(move || hash_file(&path))
            .await
            .map_err(|err| classify_io_error(target_path, io::Error::other(err)))?
            .map_err(|err| classify_io_error(target_path, err))?;
        let commit = (sha256 == revision.sha256).then(|| revision.commit.clone());
        Ok(CachedModelMetadata {
            filename: spec.filename.clone(),
            sha256,
            size_bytes,
            commit,
            updated_unix_secs: unix_now_secs(),
        })
    }

    async fn download(
        &self,
        spec: &KnownModelSpec,
        revision: &RemoteRevision,
        target_path: &Path,
        progress: ProgressFn<'_>,
    ) -> Result<(), ModelStoreError> {
        if revision.size == 0 {
            return Err(ModelStoreError::EmptyDownload {
                id: spec.id.clone(),
            });
        }

        let partial_path = self.partial_path(spec, revision);
        self.remove_partials(spec, Some(&partial_path));
        // Opening the partial file locks it, so another process cannot write
        // to it while this download runs. The length is read afterwards, so
        // no other process can append between the read and the lock.
        let mut file = self.open_partial(spec, &partial_path, StagingMode::Resume)?;
        let mut resumed = fs::metadata(&partial_path).map_or(0, |meta| meta.len());
        if resumed == revision.size {
            // Every byte is here already, and a server answers a range that
            // starts at the end with 416, so check the file without a request.
            let sha256 = digest(hash_prefix(&partial_path, resumed).await?);
            if sha256 == revision.sha256 {
                progress(resumed, revision.size);
                return install(file, &partial_path, target_path).await;
            }
        }
        if resumed >= revision.size {
            drop(file);
            remove_partial(&partial_path);
            file = self.open_partial(spec, &partial_path, StagingMode::Truncate)?;
            resumed = 0;
        }

        let needed = revision.size - resumed;
        let available = self
            .storage
            .available_space(&self.cache_dir)
            .map_err(|err| classify_io_error(&self.cache_dir, err))?;
        if available < needed {
            return Err(ModelStoreError::InsufficientSpace {
                id: spec.id.clone(),
                path: self.cache_dir.clone(),
                needed,
                available,
            });
        }

        let Download { offset, mut body } =
            self.source.fetch(&spec.remote, revision, resumed).await?;
        let mut hasher = if offset > 0 {
            info!(model = %spec.id, offset, "resuming the model download");
            hash_prefix(&partial_path, offset).await?
        } else {
            if resumed > 0 {
                // The server sent the whole file, so start the file again.
                drop(file);
                file = self.open_partial(spec, &partial_path, StagingMode::Truncate)?;
            }
            Sha256::new()
        };

        let mut received = offset;
        progress(received, revision.size);
        while let Some(chunk) = body.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(err) => {
                    keep_partial(file, &partial_path).await;
                    return Err(err.into());
                }
            };
            received += chunk.len() as u64;
            if received > revision.size {
                remove_partial(&partial_path);
                return Err(ModelStoreError::SizeMismatch {
                    id: spec.id.clone(),
                    expected: revision.size,
                    actual: received,
                });
            }
            // tokio finishes a file write on a blocking thread after
            // `write_all` returns. Flushing waits for it, so a download that
            // is cancelled while it waits for the network closes the file,
            // and releases its lock, with every received byte on disk.
            file.write_all(&chunk)
                .await
                .map_err(|err| classify_io_error(&partial_path, err))?;
            file.flush()
                .await
                .map_err(|err| classify_io_error(&partial_path, err))?;
            hasher.update(&chunk);
            progress(received, revision.size);
        }
        if received != revision.size {
            keep_partial(file, &partial_path).await;
            return Err(ModelStoreError::SizeMismatch {
                id: spec.id.clone(),
                expected: revision.size,
                actual: received,
            });
        }

        let sha256 = digest(hasher);
        if sha256 != revision.sha256 {
            remove_partial(&partial_path);
            return Err(ModelStoreError::ChecksumMismatch {
                id: spec.id.clone(),
                expected: revision.sha256,
                actual: sha256,
            });
        }
        install(file, &partial_path, target_path).await
    }

    /// Opens the partial download at `path` for writing and locks it.
    fn open_partial(
        &self,
        spec: &KnownModelSpec,
        path: &Path,
        mode: StagingMode,
    ) -> Result<Box<dyn StagingFile>, ModelStoreError> {
        self.storage
            .open_staging(path, mode)
            .map_err(|err| match err.kind() {
                io::ErrorKind::WouldBlock => ModelStoreError::Locked {
                    id: spec.id.clone(),
                },
                _ => classify_io_error(path, err),
            })
    }

    fn partial_path(&self, spec: &KnownModelSpec, revision: &RemoteRevision) -> PathBuf {
        self.cache_dir.join(
            PartialFile {
                id: spec.id.clone(),
                commit: revision.commit.clone(),
            }
            .file_name(),
        )
    }
}

/// Writes out the bytes that `file` has buffered so the next attempt can
/// resume after them. Without the flush, tokio finishes the write in the
/// background, and an attempt that starts straight away sees a shorter file
/// that is still locked.
async fn keep_partial(mut file: Box<dyn StagingFile>, partial: &Path) {
    if let Err(err) = file.flush().await {
        warn!(path = %partial.display(), error = %err, "could not write the end of a partial download");
    }
}

/// Syncs a complete partial download and renames it to `target`. The file
/// stays open, and so locked, until it has been renamed.
async fn install(
    mut file: Box<dyn StagingFile>,
    partial: &Path,
    target: &Path,
) -> Result<(), ModelStoreError> {
    file.finish()
        .await
        .map_err(|err| classify_io_error(partial, err))?;
    tokio::fs::rename(partial, target)
        .await
        .map_err(|err| classify_io_error(target, err))?;
    drop(file);
    Ok(())
}

/// Removes a partial download whose contents cannot be used.
fn remove_partial(path: &Path) {
    if fs::remove_file(path).is_ok() {
        info!(path = %path.display(), "removed a partial model download");
    }
}

/// Hashes the first `len` bytes of the partial download at `path`, so a
/// resumed download can continue the hash.
async fn hash_prefix(path: &Path, len: u64) -> Result<Sha256, ModelStoreError> {
    let owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut reader = File::open(&owned)?.take(len);
        let mut hasher = Sha256::new();
        let mut buf = vec![0_u8; 1024 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                return Ok(hasher);
            }
            hasher.update(&buf[..n]);
        }
    })
    .await
    .map_err(|err| classify_io_error(path, io::Error::other(err)))?
    .map_err(|err: io::Error| classify_io_error(path, err))
}

fn hash_file(path: &Path) -> io::Result<(Sha256Digest, u64)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 1024 * 1024];
    let mut size = 0_u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        size += n as u64;
    }
    Ok((digest(hasher), size))
}

/// Finishes `hasher` and returns its digest.
pub(crate) fn digest(hasher: Sha256) -> Sha256Digest {
    Sha256Digest::new(hasher.finalize().into())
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

/// Resolves the default directory where execution providers keep compiled
/// models: `XDG_CACHE_HOME/dp2/compiled`, falling back to
/// `HOME/.cache/dp2/compiled`.
///
/// # Examples
///
/// ```
/// use std::path::{Path, PathBuf};
///
/// use dp2_depth::default_compiled_model_dir;
///
/// assert_eq!(
///     default_compiled_model_dir(None, Some(Path::new("/home/u"))),
///     Some(PathBuf::from("/home/u/.cache/dp2/compiled"))
/// );
/// ```
#[must_use]
pub fn default_compiled_model_dir(
    xdg_cache_home: Option<&Path>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    default_model_cache_dir(xdg_cache_home, home_dir)
        .and_then(|models| models.parent().map(|dp2| dp2.join("compiled")))
}

#[cfg(test)]
mod tests;
