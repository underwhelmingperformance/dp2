// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fs::File, io::Write, os::fd::OwnedFd, path::Path};

use dp2_graph::{GraphError, Model, PatchGrid};
use rustix::fs::{self, MemfdFlags};
use tracing::{info, warn};

use crate::interface::SizeInfo;

/// What the child found out about a model's grid of patches, as
/// `docs/model-grid.md` describes.
#[derive(Debug, Default)]
pub(super) struct FittedModel {
    /// The model rewritten for a grid of the frames' shape, in a memfd. It
    /// is `None` when the session loads the model file as it is.
    pub(super) rewritten: Option<OwnedFd>,
    /// The grid that the model was exported with, or `None` for a model
    /// without a grid that dp2 can read.
    pub(super) exported: Option<PatchGrid>,
}

/// Why a model could not be rewritten into a memfd.
#[derive(Debug, thiserror::Error)]
enum RewriteError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error("could not create a memfd for the rewritten model")]
    Create(#[from] rustix::io::Errno),
    #[error("could not write the rewritten model to its memfd")]
    Write(#[from] std::io::Error),
}

impl FittedModel {
    /// Reads the grid of the model at `path`, and rewrites the model when
    /// frames of `frames` need another grid. A model that cannot be read or
    /// rewritten loads as it is, with the grid that it was exported with.
    pub(super) fn of(path: &Path, frames: Option<SizeInfo>) -> Self {
        let read = Model::load(path).and_then(|model| Ok((model.patch_grid()?, model)));
        let (exported, model) = match read {
            Ok(read) => read,
            Err(err) => {
                info!(error = %err, "the model keeps its grid, because dp2 cannot read one from it");
                return Self::default();
            }
        };
        let wanted = frames.map_or(exported, |frames| {
            exported.fitted(frames.width, frames.height)
        });
        if wanted == exported {
            return Self {
                rewritten: None,
                exported: Some(exported),
            };
        }
        match rewritten(&model, wanted) {
            Ok(memfd) => {
                info!(
                    rows = wanted.rows,
                    columns = wanted.columns,
                    "rewrote the model for a grid of the frames' shape"
                );
                Self {
                    rewritten: Some(memfd),
                    exported: Some(exported),
                }
            }
            Err(err) => {
                warn!(error = %err, "the model keeps its grid, because it could not be rewritten");
                Self {
                    rewritten: None,
                    exported: Some(exported),
                }
            }
        }
    }
}

/// `model` for `grid`, written to a memfd that ONNX Runtime opens through
/// `/proc/self/fd`.
fn rewritten(model: &Model, grid: PatchGrid) -> Result<OwnedFd, RewriteError> {
    let bytes = model.to_patch_grid(grid)?.encode();
    let mut memfd = File::from(fs::memfd_create("dp2-model", MemfdFlags::CLOEXEC)?);
    memfd.write_all(&bytes)?;
    Ok(memfd.into())
}
