// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Mutex,
};

use dp2_inference::{OutcomeKey, ProviderFailure, ProviderOutcomes};
use serde::{Deserialize, Serialize};
use tracing::warn;

/// The number of keys that the file keeps. Each new driver, ONNX Runtime or
/// model version adds a key, and the oldest ones go first.
const RECORDS_KEPT: usize = 32;

/// The failures recorded under one key.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Record {
    key: OutcomeKey,
    failures: Vec<ProviderFailure>,
}

/// [`ProviderOutcomes`] in a JSON file, so the daemon remembers between runs
/// which execution providers failed with which models.
pub(crate) struct FileProviderOutcomes {
    path: PathBuf,
    writing: Mutex<()>,
}

impl FileProviderOutcomes {
    pub(crate) fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            writing: Mutex::new(()),
        }
    }

    /// Returns `$XDG_STATE_HOME/dp2/provider-outcomes.json`, or
    /// `$HOME/.local/state/dp2/provider-outcomes.json` when `XDG_STATE_HOME`
    /// is unset.
    pub(crate) fn default_path(
        xdg_state_home: Option<&Path>,
        home: Option<&Path>,
    ) -> Option<PathBuf> {
        let state = xdg_state_home
            .map(Path::to_path_buf)
            .or_else(|| home.map(|home| home.join(".local").join("state")))?;
        Some(state.join("dp2").join("provider-outcomes.json"))
    }

    /// The records in the file. A missing file has none, and so does a file
    /// that cannot be read, which the next record replaces.
    fn read(&self) -> Vec<Record> {
        let contents = match fs::read(&self.path) {
            Ok(contents) => contents,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Vec::new(),
            Err(err) => {
                warn!(path = %self.path.display(), error = %err, "could not read the execution provider outcomes");
                return Vec::new();
            }
        };
        serde_json::from_slice(&contents).unwrap_or_else(|err| {
            warn!(path = %self.path.display(), error = %err, "ignoring unreadable execution provider outcomes");
            Vec::new()
        })
    }
}

impl ProviderOutcomes for FileProviderOutcomes {
    fn failures(&self, key: &OutcomeKey) -> Vec<ProviderFailure> {
        self.read()
            .into_iter()
            .find(|record| &record.key == key)
            .map_or_else(Vec::new, |record| record.failures)
    }

    fn record(&self, key: &OutcomeKey, failure: ProviderFailure) -> io::Result<()> {
        let _writing = self
            .writing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut records = self.read();
        let mut record = records
            .iter()
            .position(|record| &record.key == key)
            .map_or_else(
                || Record {
                    key: key.clone(),
                    failures: Vec::new(),
                },
                |index| records.remove(index),
            );
        if !record.failures.contains(&failure) {
            record.failures.push(failure);
        }
        records.push(record);
        let excess = records.len().saturating_sub(RECORDS_KEPT);
        records.drain(..excess);

        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        // A crash while writing leaves the previous file, because the rename
        // replaces it in one step.
        let staging = self.path.with_extension("json.new");
        fs::write(&staging, serde_json::to_vec_pretty(&records)?)?;
        fs::rename(&staging, &self.path)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use dp2_core::ExecutionProvider;
    use dp2_inference::{FileVersion, OutcomeKey, ProviderFailure, ProviderOutcomes};
    use pretty_assertions::assert_eq;

    use super::FileProviderOutcomes;

    fn key(model: &str, size: u64) -> OutcomeKey {
        OutcomeKey {
            model: FileVersion {
                path: PathBuf::from(model),
                size,
                modified_ns: 1,
            },
            onnx_runtime: None,
            provider_libraries: Vec::new(),
            gpu_driver: Some(7),
        }
    }

    #[test]
    fn a_missing_file_has_no_failures() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let outcomes = FileProviderOutcomes::new(dir.path().join("outcomes.json"));

        assert_eq!(outcomes.failures(&key("s.onnx", 10)), Vec::new());
        Ok(())
    }

    #[test]
    fn failures_are_read_back_under_their_own_key() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dp2").join("outcomes.json");
        let small = key("s.onnx", 10);
        let writer = FileProviderOutcomes::new(&path);
        writer.record(
            &small,
            ProviderFailure::Provider(ExecutionProvider::Migraphx),
        )?;
        writer.record(&small, ProviderFailure::Load)?;
        writer.record(
            &small,
            ProviderFailure::Provider(ExecutionProvider::Migraphx),
        )?;

        let reader = FileProviderOutcomes::new(&path);
        let files: Vec<String> = std::fs::read_dir(dir.path().join("dp2"))?
            .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
            .collect::<Result<_, _>>()?;

        assert_eq!(
            (
                reader.failures(&small),
                reader.failures(&key("s.onnx", 11)),
                files
            ),
            (
                vec![
                    ProviderFailure::Provider(ExecutionProvider::Migraphx),
                    ProviderFailure::Load
                ],
                Vec::new(),
                vec!["outcomes.json".to_owned()]
            )
        );
        Ok(())
    }
}
