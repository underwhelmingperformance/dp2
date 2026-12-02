// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    convert::Infallible,
    fmt::Write as _,
    fs::File,
    io::{self, Read},
    ops::Bound,
    path::PathBuf,
    str::FromStr,
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

use bytes::Bytes;
use futures_util::stream;
use headers::HeaderMapExt;
use http_body_util::{BodyExt, Empty, StreamBody, combinators::UnsyncBoxBody};
use hyper::{
    Method, Request, Response, StatusCode, body::Frame, header, server::conn::http1,
    service::service_fn,
};
use hyper_util::rt::TokioIo;
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::{
    io::{AsyncReadExt, AsyncSeekExt},
    net::TcpListener,
};
use tracing::{debug, warn};

/// Commit that the `main` branch of every hosted repository resolves to.
pub const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// Size of each body chunk, and the unit of rate limiting.
const CHUNK_BYTES: usize = 64 * 1024;

/// How the hub answers requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HubMode {
    /// Serve files at the normal rate.
    #[default]
    Normal,
    /// Serve files at the slow rate, so a download stays in progress for a
    /// while.
    Slow,
    /// Report the correct size and SHA-256 but flip the first byte of every
    /// download.
    Corrupt,
    /// Answer every request with `503 Service Unavailable`.
    Offline,
    /// Send the first half of every download, then break the connection.
    Interrupted,
}

/// Errors returned when parsing a [`HubMode`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown hub mode '{0}' (expected normal, slow, corrupt, offline or interrupted)")]
pub struct UnknownMode(String);

/// Parses `normal`, `slow`, `corrupt`, `offline` or `interrupted`, ignoring
/// surrounding whitespace.
///
/// # Errors
///
/// Returns [`UnknownMode`] for any other value.
///
/// # Examples
///
/// ```
/// use dp2_test_hub::HubMode;
///
/// assert_eq!("corrupt\n".parse::<HubMode>()?, HubMode::Corrupt);
/// # Ok::<(), dp2_test_hub::UnknownMode>(())
/// ```
impl FromStr for HubMode {
    type Err = UnknownMode;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "normal" => Ok(Self::Normal),
            "slow" => Ok(Self::Slow),
            "corrupt" => Ok(Self::Corrupt),
            "offline" => Ok(Self::Offline),
            "interrupted" => Ok(Self::Interrupted),
            other => Err(UnknownMode(other.to_owned())),
        }
    }
}

/// A local file served by the hub, with the size and SHA-256 that the hub
/// reports for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostedFile {
    /// Path of the local file.
    pub path: PathBuf,
    /// Lowercase hexadecimal SHA-256 of the file.
    pub sha256: String,
    /// Size of the file in bytes.
    pub size: u64,
}

impl HostedFile {
    /// Reads the file at `path` to compute its size and SHA-256.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if the file cannot be read.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::HostedFile;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let path = dir.path().join("model.onnx");
    /// std::fs::write(&path, b"abc")?;
    /// let file = HostedFile::open(&path)?;
    /// assert_eq!(
    ///     (file.size, file.sha256.as_str()),
    ///     (
    ///         3,
    ///         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    ///     )
    /// );
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn open(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let mut file = File::open(&path)?;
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
        let mut sha256 = String::with_capacity(64);
        for byte in hasher.finalize() {
            let _ = write!(sha256, "{byte:02x}");
        }
        Ok(Self { path, sha256, size })
    }
}

/// What the hub does for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Route {
    /// Redirect from `main` to the commit, with the version headers.
    Redirect { location: String, file: HostedFile },
    /// Redirect a download to the CDN path, as the Hub does.
    CdnRedirect { location: String },
    /// Stream the file from byte `start`. `corrupt` flips the first byte
    /// sent, and `stop_after` breaks the connection after that many bytes.
    Body {
        file: HostedFile,
        start: u64,
        corrupt: bool,
        bytes_per_sec: u64,
        stop_after: Option<u64>,
    },
    /// The headers of a file response, without a body.
    Head { file: HostedFile },
    /// An empty response with this status.
    Status(StatusCode),
}

/// A stand-in for the Hugging Face Hub that serves local files under
/// `/<owner>/<name>/resolve/<revision>/<path>`.
///
/// For `HEAD` or `GET` on revision `main` it answers like the Hub does for a
/// file stored in LFS: a `302` redirect to [`COMMIT`] that has the
/// `X-Repo-Commit`, `X-Linked-Size` and `X-Linked-ETag` headers. For a
/// revision that is a full commit hash it streams the file at a limited rate,
/// from the start of a `Range: bytes=<n>-` request if there is one. The hub
/// has one version of each file, so every commit has that version, as if the
/// file had never changed. A client that is pinned to an earlier commit than
/// [`COMMIT`] can therefore download from the hub. Every request is recorded
/// so tests can check which ones a client made.
#[derive(Debug)]
pub struct TestHub {
    files: BTreeMap<(String, String), HostedFile>,
    mode: RwLock<HubMode>,
    mode_file: Option<PathBuf>,
    bytes_per_sec: u64,
    slow_bytes_per_sec: u64,
    requests: Mutex<Vec<String>>,
}

impl TestHub {
    /// Creates a hub with no files that streams at `bytes_per_sec`, or at
    /// `slow_bytes_per_sec` in [`HubMode::Slow`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::{HubMode, TestHub};
    ///
    /// let hub = TestHub::new(1 << 20, 1 << 10);
    /// assert_eq!(hub.mode(), HubMode::Normal);
    /// ```
    #[must_use]
    pub fn new(bytes_per_sec: u64, slow_bytes_per_sec: u64) -> Self {
        Self {
            files: BTreeMap::new(),
            mode: RwLock::new(HubMode::Normal),
            mode_file: None,
            bytes_per_sec: bytes_per_sec.max(1),
            slow_bytes_per_sec: slow_bytes_per_sec.max(1),
            requests: Mutex::new(Vec::new()),
        }
    }

    /// Serves `file` as `path` in `repository` (in `owner/name` form).
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::{HostedFile, TestHub};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let path = dir.path().join("model.onnx");
    /// std::fs::write(&path, b"abc")?;
    /// let mut hub = TestHub::new(1 << 20, 1 << 10);
    /// hub.host("owner/repo", "onnx/model.onnx", HostedFile::open(&path)?);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn host(&mut self, repository: &str, path: &str, file: HostedFile) {
        self.files
            .insert((repository.to_owned(), path.to_owned()), file);
    }

    /// Reads the mode from `path` on every request, so a test outside the
    /// process can change it. [`TestHub::set_mode`] then has no effect, and
    /// a missing file means [`HubMode::Normal`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::{HubMode, TestHub};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let mode = dir.path().join("mode");
    /// std::fs::write(&mode, "offline")?;
    /// let hub = TestHub::new(1 << 20, 1 << 10).with_mode_file(&mode);
    /// assert_eq!(hub.mode(), HubMode::Offline);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn with_mode_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.mode_file = Some(path.into());
        self
    }

    /// Sets the mode for later requests.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::{HubMode, TestHub};
    ///
    /// let hub = TestHub::new(1 << 20, 1 << 10);
    /// hub.set_mode(HubMode::Corrupt);
    /// assert_eq!(hub.mode(), HubMode::Corrupt);
    /// ```
    pub fn set_mode(&self, mode: HubMode) {
        *self
            .mode
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = mode;
    }

    /// Returns the mode that applies to the next request.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::{HubMode, TestHub};
    ///
    /// assert_eq!(TestHub::new(1, 1).mode(), HubMode::Normal);
    /// ```
    #[must_use]
    pub fn mode(&self) -> HubMode {
        let Some(path) = &self.mode_file else {
            return *self
                .mode
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        };
        let Ok(raw) = std::fs::read_to_string(path) else {
            return HubMode::Normal;
        };
        raw.parse().unwrap_or_else(|err| {
            warn!(error = %err, "ignoring invalid mode file");
            HubMode::Normal
        })
    }

    /// Returns the requests received so far as `METHOD /path` lines.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_test_hub::TestHub;
    ///
    /// assert!(TestHub::new(1, 1).requests().is_empty());
    /// ```
    #[must_use]
    pub fn requests(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Accepts connections on `listener` and serves them until the future is
    /// dropped.
    ///
    /// # Errors
    ///
    /// Returns [`io::Error`] if accepting a connection fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_test_hub::TestHub;
    /// use tokio::net::TcpListener;
    ///
    /// # #[tokio::main]
    /// # async fn main() -> std::io::Result<()> {
    /// let listener = TcpListener::bind("127.0.0.1:0").await?;
    /// Arc::new(TestHub::new(1 << 20, 1 << 10))
    ///     .serve(listener)
    ///     .await
    /// # }
    /// ```
    pub async fn serve(self: Arc<Self>, listener: TcpListener) -> io::Result<()> {
        loop {
            let (stream, _) = listener.accept().await?;
            let hub = Arc::clone(&self);
            tokio::spawn(async move {
                let service = service_fn(move |request| {
                    let hub = Arc::clone(&hub);
                    async move { Ok::<_, Infallible>(hub.handle(&request).await) }
                });
                if let Err(err) = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await
                {
                    debug!(error = %err, "test hub connection ended with an error");
                }
            });
        }
    }

    async fn handle<B>(&self, request: &Request<B>) -> Response<UnsyncBoxBody<Bytes, io::Error>> {
        let path = request.uri().path();
        let range = request.headers().typed_get::<headers::Range>();
        let mut record = format!("{} {path}", request.method());
        if let Some(value) = request.headers().get(header::RANGE) {
            let _ = write!(record, " ({})", String::from_utf8_lossy(value.as_bytes()));
        }
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(record);
        respond(self.route(request.method(), path, range.as_ref())).await
    }

    fn route(&self, method: &Method, path: &str, range: Option<&headers::Range>) -> Route {
        let mode = self.mode();
        if mode == HubMode::Offline {
            return Route::Status(StatusCode::SERVICE_UNAVAILABLE);
        }
        if method != Method::GET && method != Method::HEAD {
            return Route::Status(StatusCode::METHOD_NOT_ALLOWED);
        }

        if let Some(cdn_path) = path.strip_prefix("/cdn/") {
            let mut parts = cdn_path.splitn(3, '/');
            let (Some(owner), Some(name), Some(file_path)) =
                (parts.next(), parts.next(), parts.next())
            else {
                return Route::Status(StatusCode::NOT_FOUND);
            };
            return match self
                .files
                .get(&(format!("{owner}/{name}"), file_path.to_owned()))
            {
                Some(file) if method == Method::GET => self.body(file.clone(), range, mode),
                Some(file) => Route::Head { file: file.clone() },
                None => Route::Status(StatusCode::NOT_FOUND),
            };
        }

        let mut parts = path.trim_start_matches('/').splitn(5, '/');
        let (Some(owner), Some(name), Some("resolve"), Some(revision), Some(file_path)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Route::Status(StatusCode::NOT_FOUND);
        };
        let key = (format!("{owner}/{name}"), file_path.to_owned());
        let Some(file) = self.files.get(&key).cloned() else {
            return Route::Status(StatusCode::NOT_FOUND);
        };

        match revision {
            "main" => Route::Redirect {
                location: format!("/{owner}/{name}/resolve/{COMMIT}/{file_path}"),
                file,
            },
            commit if !is_commit(commit) => Route::Status(StatusCode::NOT_FOUND),
            _ if method == Method::HEAD => Route::Head { file },
            _ => Route::CdnRedirect {
                location: format!("/cdn/{owner}/{name}/{file_path}"),
            },
        }
    }

    /// The body of a download of `file` for `range` in `mode`.
    fn body(&self, file: HostedFile, range: Option<&headers::Range>, mode: HubMode) -> Route {
        let Some(start) = range.map_or(Some(0), |range| range_start(range, file.size)) else {
            return Route::Status(StatusCode::RANGE_NOT_SATISFIABLE);
        };
        Route::Body {
            start,
            corrupt: mode == HubMode::Corrupt,
            bytes_per_sec: if mode == HubMode::Slow {
                self.slow_bytes_per_sec
            } else {
                self.bytes_per_sec
            },
            stop_after: (mode == HubMode::Interrupted).then(|| file.size.saturating_sub(start) / 2),
            file,
        }
    }
}

/// Whether `revision` is a full commit hash.
fn is_commit(revision: &str) -> bool {
    revision.len() == COMMIT.len() && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Returns where to start the body for `range`: its start for a
/// `bytes=<n>-` range inside the file, `0` (the whole file) for a range that
/// the hub does not support, and `None` for a range that starts at or after
/// the end, which the Hub's CDN answers with 416.
fn range_start(range: &headers::Range, size: u64) -> Option<u64> {
    match range.satisfiable_ranges(size).next() {
        Some((Bound::Included(start), Bound::Unbounded)) if start < size => Some(start),
        Some((Bound::Included(start), Bound::Unbounded)) if start >= size => None,
        None => None,
        _ => Some(0),
    }
}

fn empty() -> UnsyncBoxBody<Bytes, io::Error> {
    Empty::new().map_err(|never| match never {}).boxed_unsync()
}

fn with_status(status: StatusCode) -> Response<UnsyncBoxBody<Bytes, io::Error>> {
    let mut response = Response::new(empty());
    *response.status_mut() = status;
    response
}

async fn respond(route: Route) -> Response<UnsyncBoxBody<Bytes, io::Error>> {
    match route {
        Route::Status(status) => with_status(status),
        Route::Redirect { location, file } => Response::builder()
            .status(StatusCode::FOUND)
            .header(header::LOCATION, location)
            .header("x-repo-commit", COMMIT)
            .header("x-linked-size", file.size)
            .header("x-linked-etag", format!("\"{}\"", file.sha256))
            .body(empty())
            .unwrap_or_else(|_| with_status(StatusCode::INTERNAL_SERVER_ERROR)),
        Route::CdnRedirect { location } => Response::builder()
            .status(StatusCode::FOUND)
            .header(header::LOCATION, location)
            .body(empty())
            .unwrap_or_else(|_| with_status(StatusCode::INTERNAL_SERVER_ERROR)),
        Route::Head { file } => Response::builder()
            .header(header::CONTENT_LENGTH, file.size)
            .body(empty())
            .unwrap_or_else(|_| with_status(StatusCode::INTERNAL_SERVER_ERROR)),
        Route::Body {
            file,
            start,
            corrupt,
            bytes_per_sec,
            stop_after,
        } => {
            let opened = async {
                let mut handle = tokio::fs::File::open(&file.path).await?;
                handle.seek(io::SeekFrom::Start(start)).await?;
                Ok::<_, io::Error>(handle)
            };
            match opened.await {
                Ok(handle) => {
                    let mut response = Response::builder()
                        .header(header::CONTENT_LENGTH, file.size - start)
                        .body(throttled_body(handle, corrupt, bytes_per_sec, stop_after))
                        .unwrap_or_else(|_| with_status(StatusCode::INTERNAL_SERVER_ERROR));
                    if start > 0
                        && let Ok(range) = headers::ContentRange::bytes(start..file.size, file.size)
                    {
                        *response.status_mut() = StatusCode::PARTIAL_CONTENT;
                        response.headers_mut().typed_insert(range);
                    }
                    response
                }
                Err(err) => {
                    warn!(path = %file.path.display(), error = %err, "cannot open hosted file");
                    with_status(StatusCode::INTERNAL_SERVER_ERROR)
                }
            }
        }
    }
}

/// Streams `file` in chunks, pausing after each chunk so the transfer runs
/// at about `bytes_per_sec`. With `stop_after`, the stream ends after that
/// many bytes, before the length in `Content-Length`, and hyper then closes
/// the connection.
fn throttled_body(
    file: tokio::fs::File,
    corrupt: bool,
    bytes_per_sec: u64,
    stop_after: Option<u64>,
) -> UnsyncBoxBody<Bytes, io::Error> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "the rate only paces a test transfer, so approximate arithmetic is enough"
    )]
    let pause = Duration::from_secs_f64(CHUNK_BYTES as f64 / bytes_per_sec as f64);
    let chunks = stream::unfold(
        (file, corrupt, stop_after),
        move |(mut file, flip, remaining)| async move {
            if remaining == Some(0) {
                // Hyper flushes the bytes sent so far while the body is
                // pending, and drops them if the body ends first.
                tokio::time::sleep(pause).await;
                return None;
            }
            let limit = remaining.map_or(CHUNK_BYTES, |left| {
                usize::try_from(left).unwrap_or(usize::MAX).min(CHUNK_BYTES)
            });
            let mut buf = vec![0_u8; limit];
            let n = match file.read(&mut buf).await {
                Ok(0) => return None,
                Ok(n) => n,
                Err(err) => return Some((Err(err), (file, false, None))),
            };
            buf.truncate(n);
            if flip {
                buf[0] ^= 0xff;
            }
            tokio::time::sleep(pause).await;
            let remaining = remaining.map(|left| left - n as u64);
            Some((Ok(Frame::data(Bytes::from(buf))), (file, false, remaining)))
        },
    );
    StreamBody::new(chunks).boxed_unsync()
}

/// A file to host, given on the command line as `OWNER/NAME:PATH=FILE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostedFileArg {
    /// The repository, as `OWNER/NAME`.
    pub repository: String,
    /// The file's path inside the repository.
    pub path: String,
    /// The local file to serve.
    pub file: PathBuf,
}

/// A `--file` value that is not `OWNER/NAME:PATH=FILE`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("expected OWNER/NAME:PATH=FILE, got '{0}'")]
pub struct InvalidHostedFile(pub String);

/// Parses `OWNER/NAME:PATH=FILE`.
///
/// # Errors
///
/// Returns [`InvalidHostedFile`] if `raw` lacks a part, or if the repository
/// has no owner.
///
/// # Examples
///
/// ```
/// use std::path::PathBuf;
///
/// use dp2_test_hub::HostedFileArg;
///
/// assert_eq!(
///     "owner/repo:onnx/model.onnx=/srv/model.onnx".parse::<HostedFileArg>()?,
///     HostedFileArg {
///         repository: "owner/repo".into(),
///         path: "onnx/model.onnx".into(),
///         file: PathBuf::from("/srv/model.onnx"),
///     }
/// );
/// # Ok::<(), dp2_test_hub::InvalidHostedFile>(())
/// ```
impl FromStr for HostedFileArg {
    type Err = InvalidHostedFile;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidHostedFile(raw.into());
        let (location, file) = raw.split_once('=').ok_or_else(invalid)?;
        let (repository, path) = location.split_once(':').ok_or_else(invalid)?;
        if !repository.contains('/') || path.is_empty() || file.is_empty() {
            return Err(invalid());
        }
        Ok(Self {
            repository: repository.to_owned(),
            path: path.to_owned(),
            file: PathBuf::from(file),
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    fn hub_with_file() -> (TestHub, HostedFile) {
        let file = HostedFile {
            path: PathBuf::from("/srv/model.onnx"),
            sha256: "ab".repeat(32),
            size: 3,
        };
        let mut hub = TestHub::new(1000, 10);
        hub.host("owner/repo", "onnx/model.onnx", file.clone());
        (hub, file)
    }

    #[rstest]
    #[case::head_main(
        HubMode::Normal,
        Method::HEAD,
        "/owner/repo/resolve/main/onnx/model.onnx"
    )]
    #[case::get_commit_normal(
        HubMode::Normal,
        Method::GET,
        "/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/onnx/model.onnx"
    )]
    #[case::get_commit_slow(
        HubMode::Slow,
        Method::GET,
        "/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/onnx/model.onnx"
    )]
    #[case::get_commit_corrupt(
        HubMode::Corrupt,
        Method::GET,
        "/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/onnx/model.onnx"
    )]
    #[case::get_cdn_normal(HubMode::Normal, Method::GET, "/cdn/owner/repo/onnx/model.onnx")]
    #[case::get_cdn_slow(HubMode::Slow, Method::GET, "/cdn/owner/repo/onnx/model.onnx")]
    #[case::get_cdn_corrupt(HubMode::Corrupt, Method::GET, "/cdn/owner/repo/onnx/model.onnx")]
    #[case::get_cdn_interrupted(
        HubMode::Interrupted,
        Method::GET,
        "/cdn/owner/repo/onnx/model.onnx"
    )]
    #[case::head_commit(
        HubMode::Normal,
        Method::HEAD,
        "/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/onnx/model.onnx"
    )]
    #[case::get_an_earlier_commit(
        HubMode::Normal,
        Method::GET,
        "/owner/repo/resolve/fedcba9876543210fedcba9876543210fedcba98/onnx/model.onnx"
    )]
    #[case::head_an_earlier_commit(
        HubMode::Normal,
        Method::HEAD,
        "/owner/repo/resolve/fedcba9876543210fedcba9876543210fedcba98/onnx/model.onnx"
    )]
    #[case::an_abbreviated_commit(
        HubMode::Normal,
        Method::GET,
        "/owner/repo/resolve/fedcba9/onnx/model.onnx"
    )]
    #[case::offline(
        HubMode::Offline,
        Method::HEAD,
        "/owner/repo/resolve/main/onnx/model.onnx"
    )]
    #[case::unknown_file(
        HubMode::Normal,
        Method::HEAD,
        "/owner/repo/resolve/main/onnx/other.onnx"
    )]
    #[case::unknown_revision(
        HubMode::Normal,
        Method::GET,
        "/owner/repo/resolve/v2/onnx/model.onnx"
    )]
    #[case::not_a_resolve_path(HubMode::Normal, Method::GET, "/api/models/owner/repo")]
    #[case::post(
        HubMode::Normal,
        Method::POST,
        "/owner/repo/resolve/main/onnx/model.onnx"
    )]
    fn routes_requests(#[case] mode: HubMode, #[case] method: Method, #[case] path: &str) {
        let (hub, file) = hub_with_file();
        hub.set_mode(mode);
        let commit_path =
            "/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/onnx/model.onnx";
        let earlier_path =
            "/owner/repo/resolve/fedcba9876543210fedcba9876543210fedcba98/onnx/model.onnx";
        let cdn_path = "/cdn/owner/repo/onnx/model.onnx";

        let expected = match (mode, method.as_str(), path) {
            (HubMode::Offline, _, _) => Route::Status(StatusCode::SERVICE_UNAVAILABLE),
            (_, "POST", _) => Route::Status(StatusCode::METHOD_NOT_ALLOWED),
            (_, _, "/owner/repo/resolve/main/onnx/model.onnx") => Route::Redirect {
                location: commit_path.to_owned(),
                file: file.clone(),
            },
            (_, "HEAD", p) if p == commit_path || p == earlier_path => {
                Route::Head { file: file.clone() }
            }
            (_, "GET", p) if p == commit_path || p == earlier_path => Route::CdnRedirect {
                location: cdn_path.to_owned(),
            },
            (_, "GET", p) if p == cdn_path => Route::Body {
                file: file.clone(),
                start: 0,
                corrupt: mode == HubMode::Corrupt,
                bytes_per_sec: if mode == HubMode::Slow { 10 } else { 1000 },
                stop_after: (mode == HubMode::Interrupted).then_some(1),
            },
            _ => Route::Status(StatusCode::NOT_FOUND),
        };
        assert_eq!(hub.route(&method, path, None), expected);
    }

    #[rstest]
    #[case::from_an_offset(4.., Some(4))]
    #[case::at_the_end(10.., None)]
    #[case::bounded(2..6, Some(0))]
    fn starts_a_body_at_the_requested_offset(
        #[case] requested: impl std::ops::RangeBounds<u64>,
        #[case] expected: Option<u64>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let range = headers::Range::bytes(requested)?;
        assert_eq!(range_start(&range, 10), expected);
        Ok(())
    }

    #[rstest]
    #[case::missing_equals("owner/repo:onnx/model.onnx")]
    #[case::missing_colon("owner/repo=/srv/model.onnx")]
    #[case::bare_repository("repo:onnx/model.onnx=/srv/model.onnx")]
    #[case::empty_file("owner/repo:onnx/model.onnx=")]
    fn rejects_malformed_file_locations(#[case] raw: &str) {
        assert_eq!(
            raw.parse::<HostedFileArg>(),
            Err(InvalidHostedFile(raw.into()))
        );
    }
}
