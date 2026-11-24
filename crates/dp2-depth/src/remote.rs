// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{future::Future, pin::Pin, time::Duration};

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use headers::{Header, HeaderMapExt};
use reqwest::{
    StatusCode, Url,
    header::{HeaderMap, HeaderName, HeaderValue},
    redirect,
};
use thiserror::Error;

/// Hugging Face Hub endpoint used by [`HfModelSource::new`].
pub const HUGGING_FACE_ENDPOINT: &str = "https://huggingface.co";

/// Time allowed for establishing a connection.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Longest wait for the next chunk of a response before the transfer is
/// treated as stalled.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Time allowed for a metadata request, which has no body to stream.
const METADATA_TIMEOUT: Duration = Duration::from_secs(30);

static X_LINKED_ETAG: HeaderName = HeaderName::from_static("x-linked-etag");
static X_LINKED_SIZE: HeaderName = HeaderName::from_static("x-linked-size");
static X_REPO_COMMIT: HeaderName = HeaderName::from_static("x-repo-commit");

/// A file in a Hugging Face model repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    /// Repository in `owner/name` form.
    pub repository: String,
    /// Path of the file within the repository.
    pub path: String,
}

/// The version of a [`RemoteFile`] on the repository's `main` branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteRevision {
    /// Commit that `main` resolved to.
    pub commit: String,
    /// Lowercase hexadecimal SHA-256 of the file contents.
    pub sha256: String,
    /// Size of the file in bytes.
    pub size: u64,
}

/// Errors returned by a [`ModelSource`].
#[derive(Debug, Error)]
pub enum RemoteError {
    /// The HTTP client could not be built.
    #[error("failed to build the HTTP client: {0}")]
    Client(#[source] reqwest::Error),

    /// The Hub endpoint is not a valid URL.
    #[error("invalid Hub endpoint '{endpoint}': {reason}")]
    Endpoint {
        /// Endpoint as given.
        endpoint: String,
        /// Why it was rejected.
        reason: String,
    },

    /// The request failed before a response arrived, or the response body
    /// stopped arriving.
    #[error("request to {url} failed: {source}")]
    Request {
        /// URL of the request.
        url: String,
        /// Underlying HTTP error.
        #[source]
        source: reqwest::Error,
    },

    /// The server answered with an unexpected status.
    #[error("{url} returned HTTP {status}")]
    Status {
        /// URL of the request.
        url: String,
        /// HTTP status code.
        status: u16,
    },

    /// A header required to identify the file version was missing.
    #[error("{url} did not send the {header} header")]
    MissingHeader {
        /// URL of the request.
        url: String,
        /// Name of the missing header.
        header: &'static str,
    },

    /// A header required to identify the file version had an invalid value.
    #[error("{url} sent an invalid {header} header: {value}")]
    InvalidHeader {
        /// URL of the request.
        url: String,
        /// Name of the header.
        header: &'static str,
        /// Value as received.
        value: String,
    },
}

/// Stream of response body chunks returned by [`ModelSource::fetch`].
pub type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, RemoteError>> + Send>>;

/// The body of a download and the position of its first byte in the file.
pub struct Download {
    /// Offset of the body's first byte. It is the requested offset when the
    /// server honoured the range, and `0` when it sent the whole file.
    pub offset: u64,
    /// The bytes of the file from `offset`.
    pub body: ByteStream,
}

/// Dependency-injection port for resolving and downloading model files.
pub trait ModelSource: Send + Sync + 'static {
    /// Resolves the current version of `file` on the `main` branch without
    /// downloading it.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError`] if the server cannot be reached or does not
    /// identify the file version.
    fn resolve(
        &self,
        file: &RemoteFile,
    ) -> impl Future<Output = Result<RemoteRevision, RemoteError>> + Send;

    /// Starts downloading `file` at `revision.commit` from byte `offset` and
    /// returns the body as a stream of chunks. A server that does not support
    /// ranges sends the whole file, which [`Download::offset`] reports as `0`.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError`] if the download cannot start. Errors while
    /// streaming the body arrive as stream items.
    fn fetch(
        &self,
        file: &RemoteFile,
        revision: &RemoteRevision,
        offset: u64,
    ) -> impl Future<Output = Result<Download, RemoteError>> + Send;
}

/// [`ModelSource`] backed by the Hugging Face Hub.
///
/// [`ModelSource::resolve`] sends a `HEAD` request for `resolve/main/<path>`
/// without following the redirect to the CDN. The Hub's own response contains
/// the commit (`X-Repo-Commit`), the size (`X-Linked-Size`) and the SHA-256
/// (`X-Linked-ETag`) of the file, so checking for an update costs one request
/// and no download. [`ModelSource::fetch`] downloads `resolve/<commit>/<path>`,
/// so the bytes match the resolved revision even if `main` moves meanwhile.
#[derive(Debug, Clone)]
pub struct HfModelSource {
    endpoint: String,
    metadata: reqwest::Client,
    download: reqwest::Client,
}

impl HfModelSource {
    /// Creates a source for the public Hugging Face Hub.
    ///
    /// The HTTP clients use `rustls` with the `ring` provider. This constructor
    /// installs `ring` as the process-wide `rustls` provider unless another
    /// provider is already installed.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError::Client`] if the HTTP clients cannot be built.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::HfModelSource;
    ///
    /// let _source = HfModelSource::new()?;
    /// # Ok::<(), dp2_depth::RemoteError>(())
    /// ```
    pub fn new() -> Result<Self, RemoteError> {
        let endpoint = Url::parse(HUGGING_FACE_ENDPOINT).map_err(|err| RemoteError::Endpoint {
            endpoint: HUGGING_FACE_ENDPOINT.into(),
            reason: err.to_string(),
        })?;
        Self::with_endpoint(&endpoint)
    }

    /// Creates a source for a Hub-compatible server at `endpoint`, such as a
    /// mirror or a test server.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError::Client`] if the HTTP clients cannot be built.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{HfModelSource, Url};
    ///
    /// let endpoint = Url::parse("https://hub.example.org")?;
    /// let _source = HfModelSource::with_endpoint(&endpoint)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_endpoint(endpoint: &Url) -> Result<Self, RemoteError> {
        let _already_installed = rustls::crypto::ring::default_provider().install_default();
        let user_agent = concat!("dp2/", env!("CARGO_PKG_VERSION"));
        let metadata = reqwest::Client::builder()
            .user_agent(user_agent)
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(METADATA_TIMEOUT)
            .redirect(redirect::Policy::none())
            .build()
            .map_err(RemoteError::Client)?;
        let download = reqwest::Client::builder()
            .user_agent(user_agent)
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            .build()
            .map_err(RemoteError::Client)?;
        Ok(Self {
            endpoint: endpoint.as_str().trim_end_matches('/').to_owned(),
            metadata,
            download,
        })
    }

    fn url(&self, file: &RemoteFile, revision: &str) -> String {
        format!(
            "{}/{}/resolve/{revision}/{}",
            self.endpoint, file.repository, file.path
        )
    }
}

impl ModelSource for HfModelSource {
    async fn resolve(&self, file: &RemoteFile) -> Result<RemoteRevision, RemoteError> {
        let url = self.url(file, "main");
        let response =
            self.metadata
                .head(&url)
                .send()
                .await
                .map_err(|source| RemoteError::Request {
                    url: url.clone(),
                    source,
                })?;
        parse_revision(&url, response.status(), response.headers())
    }

    async fn fetch(
        &self,
        file: &RemoteFile,
        revision: &RemoteRevision,
        offset: u64,
    ) -> Result<Download, RemoteError> {
        let url = self.url(file, &revision.commit);
        let mut range = HeaderMap::new();
        if offset > 0
            && let Ok(header) = headers::Range::bytes(offset..)
        {
            range.typed_insert(header);
        }
        let response = self
            .download
            .get(&url)
            .headers(range)
            .send()
            .await
            .map_err(|source| RemoteError::Request {
                url: url.clone(),
                source,
            })?;
        let status = response.status();
        let start = if status == StatusCode::PARTIAL_CONTENT {
            let content_range: headers::ContentRange = required_header(&url, response.headers())?;
            match content_range.bytes_range() {
                Some((start, _)) if start == offset => offset,
                _ => {
                    return Err(RemoteError::InvalidHeader {
                        url,
                        header: "content-range",
                        value: format!("{content_range:?}"),
                    });
                }
            }
        } else if status.is_success() {
            0
        } else {
            return Err(RemoteError::Status {
                url,
                status: status.as_u16(),
            });
        };
        let stream = response.bytes_stream().map(move |chunk| {
            chunk.map_err(|source| RemoteError::Request {
                url: url.clone(),
                source,
            })
        });
        Ok(Download {
            offset: start,
            body: Box::pin(stream),
        })
    }
}

/// Reads the file version from the Hub's response to `HEAD resolve/main/...`.
///
/// The Hub answers with a redirect for files stored in LFS or Xet, and with
/// `200` for small files. In both cases this response has the version headers.
/// The CDN response at the redirect target does not.
fn parse_revision(
    url: &str,
    status: StatusCode,
    headers: &HeaderMap,
) -> Result<RemoteRevision, RemoteError> {
    if !(status.is_success() || status.is_redirection()) {
        return Err(RemoteError::Status {
            url: url.to_owned(),
            status: status.as_u16(),
        });
    }

    let LinkedEtag(sha256) = required_header(url, headers)?;
    let LinkedSize(size) = required_header(url, headers)?;
    let RepoCommit(commit) = required_header(url, headers)?;
    Ok(RemoteRevision {
        commit,
        sha256,
        size,
    })
}

fn required_header<H: Header>(url: &str, headers: &HeaderMap) -> Result<H, RemoteError> {
    let name = H::name().as_str();
    match headers.typed_try_get::<H>() {
        Ok(Some(header)) => Ok(header),
        Ok(None) => Err(RemoteError::MissingHeader {
            url: url.to_owned(),
            header: name,
        }),
        Err(_) => Err(RemoteError::InvalidHeader {
            url: url.to_owned(),
            header: name,
            value: headers
                .get(H::name())
                .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned())
                .unwrap_or_default(),
        }),
    }
}

fn single_str<'i>(
    values: &mut impl Iterator<Item = &'i HeaderValue>,
) -> Result<&'i str, headers::Error> {
    values
        .next()
        .and_then(|value| value.to_str().ok())
        .ok_or_else(headers::Error::invalid)
}

fn encode_str<E: Extend<HeaderValue>>(value: &str, values: &mut E) {
    if let Ok(value) = HeaderValue::from_str(value) {
        values.extend(std::iter::once(value));
    }
}

/// `X-Linked-ETag`: the lowercase hexadecimal SHA-256 of a file stored in LFS
/// or Xet. Small files stored in git have a 40-character blob hash here, which
/// the decoder rejects.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LinkedEtag(String);

impl Header for LinkedEtag {
    fn name() -> &'static HeaderName {
        &X_LINKED_ETAG
    }

    fn decode<'i, I>(values: &mut I) -> Result<Self, headers::Error>
    where
        I: Iterator<Item = &'i HeaderValue>,
    {
        let raw = single_str(values)?;
        let sha256 = raw
            .strip_prefix("W/")
            .unwrap_or(raw)
            .trim_matches('"')
            .to_ascii_lowercase();
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(headers::Error::invalid());
        }
        Ok(Self(sha256))
    }

    fn encode<E: Extend<HeaderValue>>(&self, values: &mut E) {
        encode_str(&format!("\"{}\"", self.0), values);
    }
}

/// `X-Linked-Size`: the size in bytes of a file stored in LFS or Xet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LinkedSize(u64);

impl Header for LinkedSize {
    fn name() -> &'static HeaderName {
        &X_LINKED_SIZE
    }

    fn decode<'i, I>(values: &mut I) -> Result<Self, headers::Error>
    where
        I: Iterator<Item = &'i HeaderValue>,
    {
        single_str(values)?
            .parse()
            .map(Self)
            .map_err(|_| headers::Error::invalid())
    }

    fn encode<E: Extend<HeaderValue>>(&self, values: &mut E) {
        values.extend(std::iter::once(HeaderValue::from(self.0)));
    }
}

/// `X-Repo-Commit`: the commit that the requested revision resolved to.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RepoCommit(String);

impl Header for RepoCommit {
    fn name() -> &'static HeaderName {
        &X_REPO_COMMIT
    }

    fn decode<'i, I>(values: &mut I) -> Result<Self, headers::Error>
    where
        I: Iterator<Item = &'i HeaderValue>,
    {
        let commit = single_str(values)?;
        if commit.is_empty() || !commit.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(headers::Error::invalid());
        }
        Ok(Self(commit.to_owned()))
    }

    fn encode<E: Extend<HeaderValue>>(&self, values: &mut E) {
        encode_str(&self.0, values);
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;

    use super::*;

    const URL: &str = "https://huggingface.co/o/r/resolve/main/onnx/model.onnx";
    const SHA: &str = "862865578e43f5b212f003400f61ce6a18ebef40e3fe1961b2c47e41cc0f5f2f";

    fn hub_headers(etag: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            X_LINKED_ETAG.clone(),
            HeaderValue::from_str(etag).expect("valid header value"),
        );
        headers.typed_insert(LinkedSize(98_538_392));
        headers.typed_insert(RepoCommit(
            "feb41e6075fd295590ea47619c039aef59cfb929".into(),
        ));
        headers
    }

    #[test]
    fn parses_hub_redirect_headers() -> Result<(), RemoteError> {
        let revision = parse_revision(URL, StatusCode::FOUND, &hub_headers(&format!("\"{SHA}\"")))?;

        assert_eq!(
            revision,
            RemoteRevision {
                commit: "feb41e6075fd295590ea47619c039aef59cfb929".into(),
                sha256: SHA.into(),
                size: 98_538_392,
            }
        );
        Ok(())
    }

    #[test]
    fn rejects_a_git_blob_etag() {
        let result = parse_revision(
            URL,
            StatusCode::OK,
            &hub_headers("\"630d78739f1480d797dc8ce862041f6d3695413c\""),
        );

        assert_matches!(
            result,
            Err(RemoteError::InvalidHeader {
                header: "x-linked-etag",
                ..
            })
        );
    }

    #[test]
    fn reports_missing_version_headers() {
        let result = parse_revision(URL, StatusCode::FOUND, &HeaderMap::new());

        assert_matches!(
            result,
            Err(RemoteError::MissingHeader {
                header: "x-linked-etag",
                ..
            })
        );
    }

    #[test]
    fn reports_unauthorised_repositories() {
        let result = parse_revision(URL, StatusCode::UNAUTHORIZED, &HeaderMap::new());

        assert_matches!(result, Err(RemoteError::Status { status: 401, .. }));
    }
}
