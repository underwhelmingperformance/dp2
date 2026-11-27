// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
    time::UNIX_EPOCH,
};

use dp2_core::ExecutionProvider;
use serde::{Deserialize, Serialize};
use tracing::warn;

/// A file as dp2 found it: its path, size and modification time. A file that
/// changes is a new version.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileVersion {
    /// The file's path.
    pub path: PathBuf,
    /// The file's size in bytes.
    pub size: u64,
    /// The file's modification time, in nanoseconds since the Unix epoch.
    pub modified_ns: u64,
}

impl FileVersion {
    /// Reads the version of the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns the operating system's error when the file cannot be read.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_inference::FileVersion;
    ///
    /// let version = FileVersion::of("/usr/lib/libonnxruntime.so".as_ref())?;
    /// println!("{} bytes", version.size);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn of(path: &Path) -> io::Result<Self> {
        let metadata = std::fs::metadata(path)?;
        let modified = metadata
            .modified()?
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Ok(Self {
            path: path.to_owned(),
            size: metadata.len(),
            modified_ns: u64::try_from(modified.as_nanos()).unwrap_or(u64::MAX),
        })
    }
}

/// The software that decides whether an execution provider can run a model
/// on this machine. A recorded failure applies only while all of it stays the
/// same, so a new driver, ONNX Runtime or plugin gets another try.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OutcomeKey {
    /// The model file.
    pub model: FileVersion,
    /// The ONNX Runtime library, when dp2 loads a given file.
    pub onnx_runtime: Option<FileVersion>,
    /// The execution provider plugin libraries.
    pub provider_libraries: Vec<FileVersion>,
    /// The version of the GPU's Vulkan driver, when dp2 opened a GPU.
    pub gpu_driver: Option<u32>,
}

/// A failure that the daemon remembers between runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFailure {
    /// The inference process failed while it loaded the model under the
    /// `auto` preference, before it reported its provider.
    Load,
    /// The provider kept failing while it ran the model.
    Provider(ExecutionProvider),
}

/// Dependency-injection port for the failures that the daemon remembers.
pub trait ProviderOutcomes: Send + Sync {
    /// The failures recorded under `key`.
    fn failures(&self, key: &OutcomeKey) -> Vec<ProviderFailure>;

    /// Records `failure` under `key`.
    ///
    /// # Errors
    ///
    /// Returns the operating system's error when the record cannot be saved.
    fn record(&self, key: &OutcomeKey, failure: ProviderFailure) -> io::Result<()>;
}

/// Records failures of one model's inference processes under that model's
/// [`OutcomeKey`]. Without a key, as when the model file cannot be read, it
/// records nothing.
#[derive(Clone)]
pub struct OutcomeRecorder {
    outcomes: Option<(Arc<dyn ProviderOutcomes>, OutcomeKey)>,
}

impl OutcomeRecorder {
    /// A recorder that saves failures to `outcomes` under `key`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn store() -> std::sync::Arc<dyn dp2_inference::ProviderOutcomes> { unimplemented!() }
    /// use dp2_inference::{FileVersion, OutcomeKey, OutcomeRecorder};
    ///
    /// let key = OutcomeKey {
    ///     model: FileVersion::of("model.onnx".as_ref())?,
    ///     onnx_runtime: None,
    ///     provider_libraries: Vec::new(),
    ///     gpu_driver: None,
    /// };
    /// let _recorder = OutcomeRecorder::new(store(), key);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn new(outcomes: Arc<dyn ProviderOutcomes>, key: OutcomeKey) -> Self {
        Self {
            outcomes: Some((outcomes, key)),
        }
    }

    /// A recorder that records nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::{OutcomeRecorder, ProviderFailure};
    ///
    /// OutcomeRecorder::disabled().record(ProviderFailure::Load);
    /// ```
    #[must_use]
    pub const fn disabled() -> Self {
        Self { outcomes: None }
    }

    /// The failures recorded under this recorder's key.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::OutcomeRecorder;
    ///
    /// assert_eq!(OutcomeRecorder::disabled().failures(), Vec::new());
    /// ```
    #[must_use]
    pub fn failures(&self) -> Vec<ProviderFailure> {
        self.outcomes
            .as_ref()
            .map_or_else(Vec::new, |(outcomes, key)| outcomes.failures(key))
    }

    /// Records `failure`. A record that cannot be saved is logged.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ExecutionProvider;
    /// use dp2_inference::{OutcomeRecorder, ProviderFailure};
    ///
    /// OutcomeRecorder::disabled().record(ProviderFailure::Provider(ExecutionProvider::Cuda));
    /// ```
    pub fn record(&self, failure: ProviderFailure) {
        let Some((outcomes, key)) = &self.outcomes else {
            return;
        };
        if let Err(err) = outcomes.record(key, failure) {
            warn!(error = %err, ?failure, "could not record the execution provider's failure");
        }
    }
}
