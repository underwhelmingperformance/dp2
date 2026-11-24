// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use dp2_core::{ModelDescriptor, ModelId, ModelState, ModelTier};

use crate::{DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy, ModelCache};

/// A configured Depth Pro 2 ONNX model entry stored in [`ModelCatalog`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelEntry {
    /// Human- and machine-readable metadata for UI and Varlink listing.
    pub descriptor: ModelDescriptor,
    /// ONNX Runtime configuration used to instantiate this model.
    pub config: DepthPro2Config,
    /// Whether the model cache can download this model when its file is
    /// missing.
    pub downloadable: bool,
}

/// Registry of the Depth Pro 2 ONNX models that a daemon can select.
#[derive(Debug, Clone, Default)]
pub struct ModelCatalog {
    entries: BTreeMap<ModelId, ModelEntry>,
}

impl ModelCatalog {
    /// Creates an empty model catalogue.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCatalog;
    ///
    /// let catalog = ModelCatalog::new();
    /// assert!(catalog.models().is_empty());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a single [`ModelEntry`], replacing any entry with the same id.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let mut catalog = ModelCatalog::new();
    /// catalog.register(ModelCatalog::entry_from_config(
    ///     None,
    ///     DepthPro2Config::new("models/depthpro2-s-stream4.onnx"),
    /// ));
    /// assert_eq!(catalog.models().len(), 1);
    /// ```
    pub fn register(&mut self, entry: ModelEntry) {
        self.entries.insert(entry.descriptor.id.clone(), entry);
    }

    /// Infers a [`ModelEntry`] from a model path and optional explicit id.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use dp2_core::{ModelId, ModelState};
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let entry = ModelCatalog::entry_from_config(
    ///     None,
    ///     DepthPro2Config::new(Path::new("models/depthpro2-b-stream4.onnx")),
    /// );
    /// assert_eq!(
    ///     (entry.descriptor.id, entry.descriptor.size_label.as_str()),
    ///     (ModelId::new("b-stream4"), "B (97M)")
    /// );
    /// assert_eq!(entry.descriptor.state, ModelState::Remote);
    /// ```
    #[must_use]
    pub fn entry_from_config(id: Option<ModelId>, config: DepthPro2Config) -> ModelEntry {
        let stem = config
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let lower = stem.to_ascii_lowercase();
        let inferred_id = id.unwrap_or_else(|| {
            let trimmed = lower
                .strip_prefix("depthpro2-")
                .or_else(|| lower.strip_prefix("depth-pro-2-"))
                .unwrap_or(&lower);
            ModelId::new(trimmed)
        });

        let (tier, streaming) = classify_model_stem(&lower);
        let (name, size_label, description) = tier_text(tier, streaming, inferred_id.as_str());
        let state = file_state(&config.model_path);

        ModelEntry {
            descriptor: ModelDescriptor {
                id: inferred_id,
                name,
                description,
                size_label,
                tier,
                streaming,
                state,
                job_id: None,
                last_error: None,
            },
            config,
            downloadable: false,
        }
    }

    /// Scans `dir` for `*.onnx` files and registers each discovered Depth Pro 2
    /// model using the shared ONNX Runtime settings.
    ///
    /// Non-existent directories are treated as empty catalogues so
    /// socket-activated services can start cleanly before weights are
    /// downloaded.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{FocalLengthPolicy, ModelCatalog};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("depthpro2-s-stream4.onnx"), b"")?;
    /// std::fs::write(dir.path().join("depthpro2-b-stream4.onnx"), b"")?;
    /// let catalog =
    ///     ModelCatalog::from_directory(dir.path(), None, &FocalLengthPolicy::default(), None);
    /// assert_eq!(catalog.models().len(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn from_directory(
        dir: &Path,
        ort_dylib_path: Option<&Path>,
        focal_length: &FocalLengthPolicy,
        intra_threads: Option<usize>,
    ) -> Self {
        let mut catalog = Self::new();
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return catalog;
        };

        let mut paths: Vec<PathBuf> = read_dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
            })
            .collect();
        paths.sort();

        for path in paths {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if stem.contains("focal") && !stem.contains("auto") {
                continue;
            }
            let config = DepthPro2Config {
                model_path: path,
                ort_dylib_path: ort_dylib_path.map(Path::to_path_buf),
                focal_length: focal_length.clone(),
                intra_threads,
                execution_provider: ExecutionProviderPreference::Auto,
            };
            catalog.register(Self::entry_from_config(None, config));
        }

        catalog
    }

    /// Applies `preference` to every model currently registered in the
    /// catalogue.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{ExecutionProviderPreference, ModelCatalog};
    ///
    /// let catalog = ModelCatalog::new().with_execution_provider(ExecutionProviderPreference::Cuda);
    /// assert_eq!(catalog.first_local_id(), None);
    /// ```
    #[must_use]
    pub fn with_execution_provider(mut self, preference: ExecutionProviderPreference) -> Self {
        for entry in self.entries.values_mut() {
            entry.config.execution_provider = preference;
        }
        self
    }

    /// Adds the built-in models of `cache` that are not already registered.
    ///
    /// Each entry copies the ONNX Runtime settings from `template` and points
    /// at the model's file in the cache directory. A model whose file is
    /// missing is added only when `include_remote` is `true`, and is then
    /// marked as downloadable.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_depth::{
    ///     DepthPro2Config, HfModelSource, ModelCache, ModelCatalog, OsStagingStorage,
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
    /// let template = DepthPro2Config::new("unused.onnx");
    /// assert_eq!(
    ///     ModelCatalog::new()
    ///         .with_cached_models(&cache, &template, true)
    ///         .models()
    ///         .len(),
    ///     4
    /// );
    /// assert!(
    ///     ModelCatalog::new()
    ///         .with_cached_models(&cache, &template, false)
    ///         .models()
    ///         .is_empty()
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_cached_models<S>(
        mut self,
        cache: &ModelCache<S>,
        template: &DepthPro2Config,
        include_remote: bool,
    ) -> Self {
        for spec in cache.known_specs() {
            if self.entries.contains_key(&spec.id) {
                continue;
            }
            let state = if cache.cached_path(&spec.id).is_some() {
                ModelState::Local
            } else {
                ModelState::Remote
            };
            if state == ModelState::Remote && !include_remote {
                continue;
            }
            let config = DepthPro2Config {
                model_path: cache.cache_dir().join(&spec.filename),
                ..template.clone()
            };
            self.entries.insert(
                spec.id.clone(),
                ModelEntry {
                    descriptor: spec.descriptor(state),
                    config,
                    downloadable: include_remote,
                },
            );
        }
        self
    }

    /// Returns the entry for `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    /// use dp2_depth::ModelCatalog;
    ///
    /// assert_eq!(ModelCatalog::new().get(&ModelId::new("s")), None);
    /// ```
    #[must_use]
    pub fn get(&self, id: &ModelId) -> Option<&ModelEntry> {
        self.entries.get(id)
    }

    /// Returns the entries ordered by tier, then streaming flag, then id.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCatalog;
    ///
    /// assert!(ModelCatalog::new().entries().is_empty());
    /// ```
    #[must_use]
    pub fn entries(&self) -> Vec<&ModelEntry> {
        let mut entries: Vec<&ModelEntry> = self.entries.values().collect();
        entries.sort_by(|a, b| {
            let (a, b) = (&a.descriptor, &b.descriptor);
            (a.tier, a.streaming, &a.id).cmp(&(b.tier, b.streaming, &b.id))
        });
        entries
    }

    /// Returns the model descriptors in [`ModelCatalog::entries`] order.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCatalog;
    ///
    /// assert!(ModelCatalog::new().models().is_empty());
    /// ```
    #[must_use]
    pub fn models(&self) -> Vec<ModelDescriptor> {
        self.entries()
            .into_iter()
            .map(|entry| entry.descriptor.clone())
            .collect()
    }

    /// Returns the first model, in [`ModelCatalog::entries`] order, whose file
    /// is on disk.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCatalog;
    ///
    /// assert_eq!(ModelCatalog::new().first_local_id(), None);
    /// ```
    #[must_use]
    pub fn first_local_id(&self) -> Option<ModelId> {
        self.entries()
            .into_iter()
            .find(|entry| entry.config.model_path.is_file())
            .map(|entry| entry.descriptor.id.clone())
    }
}

fn file_state(path: &Path) -> ModelState {
    if path.is_file() {
        ModelState::Local
    } else {
        ModelState::Remote
    }
}

/// Infers the tier and streaming flag from a lower-case model file stem such
/// as `depthpro2-b-stream4`, using the hyphen- or underscore-separated tokens.
fn classify_model_stem(lower: &str) -> (ModelTier, bool) {
    let tokens: Vec<&str> = lower.split(['-', '_']).collect();
    let streaming = tokens.iter().any(|t| t.starts_with("stream"));
    let tier = [
        ("s", ModelTier::Small),
        ("b", ModelTier::Base),
        ("l", ModelTier::Large),
        ("h", ModelTier::Huge),
    ]
    .into_iter()
    .find_map(|(token, tier)| tokens.contains(&token).then_some(tier))
    .unwrap_or(ModelTier::Custom);
    (tier, streaming)
}

/// Returns the display name, size label and description for a tier.
fn tier_text(tier: ModelTier, streaming: bool, id: &str) -> (String, String, String) {
    let suffix = if streaming { " (Streaming)" } else { "" };
    let (letter, size_label, description) = match tier {
        ModelTier::Small => ("S", "S (24M)", "Fast 24M-parameter Depth Pro 2 model"),
        ModelTier::Base => ("B", "B (97M)", "Balanced 97M-parameter Depth Pro 2 model"),
        ModelTier::Large => (
            "L",
            "L (334M)",
            "High-detail 334M-parameter Depth Pro 2 model",
        ),
        ModelTier::Huge => (
            "H+",
            "H+ (872M)",
            "Highest-accuracy 872M-parameter Depth Pro 2 model",
        ),
        ModelTier::Custom => {
            return (
                format!("Depth Pro 2 ({id})"),
                "Custom".into(),
                "Custom Depth Pro 2 ONNX model".into(),
            );
        }
    };
    (
        format!("Depth Pro 2 {letter}{suffix}"),
        size_label.into(),
        description.into(),
    )
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::small("depthpro2-s", ModelTier::Small, false)]
    #[case::small_stream("depthpro2-s-stream4", ModelTier::Small, true)]
    #[case::base_underscore("depth_pro_2_b", ModelTier::Base, false)]
    #[case::huge("depth-pro-2-h-stream4", ModelTier::Huge, true)]
    #[case::custom("my-model", ModelTier::Custom, false)]
    fn classifies_model_stems(
        #[case] stem: &str,
        #[case] tier: ModelTier,
        #[case] streaming: bool,
    ) {
        assert_eq!(classify_model_stem(stem), (tier, streaming));
    }

    #[test]
    fn from_directory_discovers_models_and_skips_standalone_focal() -> Result<(), std::io::Error> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("depthpro2-s-stream4.onnx"), b"stub")?;
        std::fs::write(dir.path().join("depthpro2-b.onnx"), b"stub")?;
        std::fs::write(dir.path().join("focal.onnx"), b"stub")?;
        std::fs::write(dir.path().join("README.txt"), b"ignore")?;

        let catalog =
            ModelCatalog::from_directory(dir.path(), None, &FocalLengthPolicy::default(), None);
        let ids: Vec<ModelId> = catalog.models().into_iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![ModelId::new("s-stream4"), ModelId::new("b")]);
        assert_eq!(catalog.first_local_id(), Some(ModelId::new("s-stream4")));
        Ok(())
    }
}
