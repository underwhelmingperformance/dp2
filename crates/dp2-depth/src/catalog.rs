// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use dp2_core::{
    DepthError, DepthEstimator, ModelDescriptor, ModelFactory, ModelId, ModelRefreshReport,
    ModelRefreshStatus, ModelTier,
};

use crate::{
    DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy, ModelCache,
    OnnxDepthPro2Estimator, RefreshOutcome,
};

/// A configured Depth Pro 2 ONNX model entry stored in [`ModelCatalog`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelEntry {
    /// Human- and machine-readable metadata for UI and Varlink listing.
    pub descriptor: ModelDescriptor,
    /// ONNX Runtime configuration used to instantiate this model.
    pub config: DepthPro2Config,
}

/// Catalog of Depth Pro 2 ONNX models implementing [`ModelFactory`] for runtime
/// model-size switching.
#[derive(Clone, Default)]
pub struct ModelCatalog {
    entries: BTreeMap<ModelId, ModelEntry>,
    cache: Option<Arc<ModelCache>>,
}

impl std::fmt::Debug for ModelCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelCatalog")
            .field("entries", &self.entries)
            .field("has_cache", &self.cache.is_some())
            .finish()
    }
}

impl ModelCatalog {
    /// Creates an empty model catalog.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelFactory;
    /// use dp2_depth::ModelCatalog;
    ///
    /// let catalog = ModelCatalog::new();
    /// assert!(catalog.list_models().is_empty());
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
    /// use dp2_core::{ModelDescriptor, ModelFactory, ModelId, ModelTier};
    /// use dp2_depth::{DepthPro2Config, ModelCatalog, ModelEntry};
    ///
    /// let mut catalog = ModelCatalog::new();
    /// catalog.register(ModelEntry {
    ///     descriptor: ModelDescriptor {
    ///         id: ModelId::new("s-stream4"),
    ///         name: "Depth Pro 2 S (Streaming)".into(),
    ///         description: "Temporally consistent 24M parameter model".into(),
    ///         size_label: "S (24M)".into(),
    ///         tier: ModelTier::Small,
    ///         streaming: true,
    ///         available: true,
    ///     },
    ///     config: DepthPro2Config::new("models/depthpro2-s-stream4.onnx"),
    /// });
    /// assert_eq!(catalog.list_models().len(), 1);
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
    /// use dp2_core::ModelId;
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let entry = ModelCatalog::entry_from_config(
    ///     None,
    ///     DepthPro2Config::new(Path::new("models/depthpro2-b-stream4.onnx")),
    /// );
    /// assert_eq!(entry.descriptor.id, ModelId::new("b-stream4"));
    /// assert_eq!(entry.descriptor.size_label, "B (97M)");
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
        let available = config.model_path.is_file();

        ModelEntry {
            descriptor: ModelDescriptor {
                id: inferred_id,
                name,
                description,
                size_label,
                tier,
                streaming,
                available,
            },
            config,
        }
    }

    /// Scans `dir` for `*.onnx` files and registers each discovered Depth Pro 2
    /// model using the shared ONNX Runtime settings.
    ///
    /// Non-existent directories are treated as empty catalogs so
    /// socket-activated services can start cleanly before weights are
    /// downloaded.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelFactory;
    /// use dp2_depth::{FocalLengthPolicy, ModelCatalog};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("depthpro2-s-stream4.onnx"), b"")?;
    /// std::fs::write(dir.path().join("depthpro2-b-stream4.onnx"), b"")?;
    /// let catalog =
    ///     ModelCatalog::from_directory(dir.path(), None, &FocalLengthPolicy::default(), None);
    /// assert_eq!(catalog.list_models().len(), 2);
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

    /// Applies `preference` to every model currently registered in the catalog.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{ExecutionProviderPreference, ModelCatalog};
    ///
    /// let catalog = ModelCatalog::new().with_execution_provider(ExecutionProviderPreference::Cuda);
    /// assert_eq!(catalog.first_available_id(), None);
    /// ```
    #[must_use]
    pub fn with_execution_provider(mut self, preference: ExecutionProviderPreference) -> Self {
        for entry in self.entries.values_mut() {
            entry.config.execution_provider = preference;
        }
        self
    }

    /// Attaches a [`ModelCache`] for automatic on-demand downloading and safe
    /// refreshing of Depth Pro 2 ONNX models.
    ///
    /// Any built-in model from `cache` that is not already registered locally
    /// is added so users can switch to it and download it into the cache on
    /// demand.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::ModelFactory;
    /// use dp2_depth::{ExecutionProviderPreference, FocalLengthPolicy, ModelCache, ModelCatalog};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cache = Arc::new(ModelCache::new(dir.path()));
    /// let catalog = ModelCatalog::new().with_auto_cache(
    ///     cache,
    ///     None,
    ///     &FocalLengthPolicy::default(),
    ///     None,
    ///     ExecutionProviderPreference::Auto,
    /// );
    /// assert!(!catalog.list_models().is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn with_auto_cache(
        mut self,
        cache: Arc<ModelCache>,
        ort_dylib_path: Option<&Path>,
        focal_length: &FocalLengthPolicy,
        intra_threads: Option<usize>,
        execution_provider: ExecutionProviderPreference,
    ) -> Self {
        for spec in cache.known_specs() {
            if self.entries.contains_key(&spec.id) {
                continue;
            }
            let target_path = cache.cache_dir().join(&spec.filename);
            let config = DepthPro2Config {
                model_path: target_path,
                ort_dylib_path: ort_dylib_path.map(Path::to_path_buf),
                focal_length: focal_length.clone(),
                intra_threads,
                execution_provider,
            };
            self.entries.insert(
                spec.id.clone(),
                ModelEntry {
                    descriptor: spec.descriptor(true),
                    config,
                },
            );
        }
        self.cache = Some(cache);
        self
    }

    /// Returns the first available model identifier in deterministic order, if
    /// any.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ModelCatalog;
    ///
    /// let catalog = ModelCatalog::new();
    /// assert_eq!(catalog.first_available_id(), None);
    /// ```
    #[must_use]
    pub fn first_available_id(&self) -> Option<ModelId> {
        self.list_models()
            .into_iter()
            .find(|m| m.available)
            .map(|m| m.id)
    }
}

impl ModelFactory for ModelCatalog {
    fn list_models(&self) -> Vec<ModelDescriptor> {
        let mut models: Vec<ModelDescriptor> = self
            .entries
            .values()
            .map(|e| e.descriptor.clone())
            .collect();
        models.sort_by(|a, b| (a.tier, a.streaming, &a.id).cmp(&(b.tier, b.streaming, &b.id)));
        models
    }

    fn load_model(&self, id: &ModelId) -> Result<Box<dyn DepthEstimator>, DepthError> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| DepthError::Inference(format!("unknown Depth Pro 2 model '{id}'")))?;
        let mut config = entry.config.clone();
        if !config.model_path.is_file()
            && let Some(ref cache) = self.cache
        {
            config.model_path = cache.ensure_model(id)?;
        }
        let estimator = OnnxDepthPro2Estimator::from_config(&config)?;
        Ok(Box::new(estimator))
    }

    fn refresh_models(&self) -> Vec<ModelRefreshReport> {
        let Some(ref cache) = self.cache else {
            return Vec::new();
        };

        cache
            .refresh_cached_models()
            .into_iter()
            .map(|(id, result)| match result {
                Ok(RefreshOutcome::Updated { .. }) => ModelRefreshReport {
                    id,
                    status: ModelRefreshStatus::Updated,
                    message: None,
                },
                Ok(RefreshOutcome::UpToDate { .. }) => ModelRefreshReport {
                    id,
                    status: ModelRefreshStatus::UpToDate,
                    message: None,
                },
                Ok(RefreshOutcome::FallbackToCached { warning, .. }) => ModelRefreshReport {
                    id,
                    status: ModelRefreshStatus::FallbackCached,
                    message: Some(warning),
                },
                Err(err) => ModelRefreshReport {
                    id,
                    status: ModelRefreshStatus::Failed,
                    message: Some(err.to_string()),
                },
            })
            .collect()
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
        let ids: Vec<ModelId> = catalog.list_models().into_iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![ModelId::new("s-stream4"), ModelId::new("b")]);
        assert_eq!(
            catalog.first_available_id(),
            Some(ModelId::new("s-stream4"))
        );
        Ok(())
    }
}
