// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Test doubles shared by the unit tests of this crate.

use std::{
    collections::HashMap,
    future::Future,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use bytes::Bytes;
use dp2_core::{ModelId, ModelTier};
use futures_util::{StreamExt, stream};
use sha2::{Digest, Sha256};

use crate::{
    ByteStream, Commit, Download, KnownModelSpec, ModelSource, RemoteError, RemoteFile,
    RemoteRevision, Sha256Digest,
};

/// Returns a small-tier model specification for `id` whose remote file the
/// fake source serves.
pub(crate) fn spec(id: &str) -> KnownModelSpec {
    KnownModelSpec {
        id: ModelId::new(id),
        filename: format!("depthpro2-{id}.onnx"),
        name: format!("Depth Pro 2 {id}"),
        size_label: "24M".into(),
        tier: ModelTier::Small,
        streaming: false,
        description: "Fake model".into(),
        remote: RemoteFile {
            repository: "owner/repo".into(),
            path: format!("onnx/{id}.onnx"),
        },
        pinned: None,
    }
}

/// Parses a commit that a test writes out.
pub(crate) fn test_commit(raw: &str) -> Commit {
    raw.parse().expect("the test's commit is hexadecimal")
}

pub(crate) fn sha256_of(bytes: &[u8]) -> Sha256Digest {
    Sha256Digest::new(Sha256::digest(bytes).into())
}

/// What the fake server sends for the next requests.
#[derive(Clone)]
pub(crate) enum Remote {
    /// Reports `revision` and sends `body` when fetched.
    Serves {
        revision: RemoteRevision,
        body: Vec<u8>,
    },
    /// Sends the first chunk of `body` and then nothing more.
    Stalls {
        revision: RemoteRevision,
        body: Vec<u8>,
    },
    /// Fails every request with HTTP 503.
    Offline,
}

impl Remote {
    pub(crate) fn serving(body: &[u8], commit: &str) -> Self {
        Self::Serves {
            revision: RemoteRevision {
                commit: test_commit(commit),
                sha256: sha256_of(body),
                size: body.len() as u64,
            },
            body: body.to_vec(),
        }
    }
}

pub(crate) struct FakeSource {
    remote: Mutex<Remote>,
    /// The body of every revision that the source has served, by commit, so
    /// a fetch of an earlier revision gets that revision's bytes.
    history: Mutex<HashMap<Commit, Vec<u8>>>,
    /// Remotes that replace `remote` for single files, keyed by path.
    files: Mutex<HashMap<String, Remote>>,
    resolves: AtomicUsize,
    fetches: AtomicUsize,
    offsets: Mutex<Vec<u64>>,
    ignores_ranges: AtomicBool,
    stalled: Arc<tokio::sync::Notify>,
}

impl FakeSource {
    pub(crate) fn new(remote: Remote) -> Arc<Self> {
        let history = Mutex::new(HashMap::new());
        remember(&history, &remote);
        Arc::new(Self {
            remote: Mutex::new(remote),
            history,
            files: Mutex::new(HashMap::new()),
            resolves: AtomicUsize::new(0),
            fetches: AtomicUsize::new(0),
            offsets: Mutex::new(Vec::new()),
            ignores_ranges: AtomicBool::new(false),
            stalled: Arc::new(tokio::sync::Notify::new()),
        })
    }

    /// Waits until a download from a [`Remote::Stalls`] remote has received
    /// its first bytes and is waiting for the rest.
    pub(crate) async fn stalled(&self) {
        self.stalled.notified().await;
    }

    pub(crate) fn set(&self, remote: Remote) {
        remember(&self.history, &remote);
        *self
            .remote
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = remote;
    }

    /// Makes `remote` answer the requests for the file of model `id` only.
    pub(crate) fn set_for(&self, id: &str, remote: Remote) {
        self.files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(spec(id).remote.path, remote);
    }

    fn current(&self, file: &RemoteFile) -> Remote {
        let files = self
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(remote) = files.get(&file.path) {
            return remote.clone();
        }
        self.remote
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Makes the server send the whole file whatever offset is requested, as
    /// a server without range support does.
    pub(crate) fn ignore_ranges(&self) {
        self.ignores_ranges.store(true, Ordering::SeqCst);
    }

    /// Returns the offset of every fetch so far.
    pub(crate) fn fetch_offsets(&self) -> Vec<u64> {
        self.offsets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn requests(&self) -> (usize, usize) {
        (
            self.resolves.load(Ordering::SeqCst),
            self.fetches.load(Ordering::SeqCst),
        )
    }
}

/// Records the body that `remote` serves under its commit.
fn remember(history: &Mutex<HashMap<Commit, Vec<u8>>>, remote: &Remote) {
    if let Remote::Serves { revision, body } = remote {
        history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(revision.commit.clone(), body.clone());
    }
}

fn offline() -> RemoteError {
    RemoteError::Status {
        url: "https://hub.invalid/owner/repo".into(),
        status: 503,
    }
}

impl ModelSource for Arc<FakeSource> {
    fn resolve(
        &self,
        file: &RemoteFile,
    ) -> impl Future<Output = Result<RemoteRevision, RemoteError>> + Send {
        self.resolves.fetch_add(1, Ordering::SeqCst);
        std::future::ready(match self.current(file) {
            Remote::Serves { revision, .. } | Remote::Stalls { revision, .. } => Ok(revision),
            Remote::Offline => Err(offline()),
        })
    }

    fn fetch(
        &self,
        file: &RemoteFile,
        revision: &RemoteRevision,
        offset: u64,
    ) -> impl Future<Output = Result<Download, RemoteError>> + Send {
        self.fetches.fetch_add(1, Ordering::SeqCst);
        self.offsets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(offset);
        let start = if self.ignores_ranges.load(Ordering::SeqCst) {
            0
        } else {
            offset
        };
        let skip = usize::try_from(start).unwrap_or(usize::MAX);
        let earlier = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&revision.commit)
            .cloned();
        let current = match (self.current(file), earlier) {
            (Remote::Serves { revision, .. }, Some(body)) => Remote::Serves { revision, body },
            (current, _) => current,
        };
        let response = match current {
            Remote::Serves { body, .. } => {
                let chunks: Vec<Result<Bytes, RemoteError>> = body
                    .get(skip..)
                    .unwrap_or_default()
                    .chunks(4)
                    .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
                    .collect();
                // Yield before each chunk, as a network stream does, so other
                // tasks observe the progress between chunks.
                let body: ByteStream = Box::pin(stream::iter(chunks).then(|chunk| async move {
                    tokio::task::yield_now().await;
                    chunk
                }));
                Ok(Download {
                    offset: start,
                    body,
                })
            }
            Remote::Stalls { body, .. } => {
                let rest = body.get(skip..).unwrap_or_default();
                let first = Ok(Bytes::copy_from_slice(&rest[..rest.len().min(4)]));
                let stalled = Arc::clone(&self.stalled);
                let body: ByteStream = Box::pin(futures_util::StreamExt::chain(
                    stream::iter([first]),
                    stream::poll_fn(move |_| {
                        stalled.notify_one();
                        std::task::Poll::Pending
                    }),
                ));
                Ok(Download {
                    offset: start,
                    body,
                })
            }
            Remote::Offline => Err(offline()),
        };
        std::future::ready(response)
    }
}

/// Returns the names of the staging files in `dir`, sorted.
pub(crate) fn staging_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read cache dir")
        .flatten()
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
        })
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}
