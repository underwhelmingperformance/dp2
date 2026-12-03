// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use dp2_core::{ExecutionProvider, ModelId, ModelTier};
use dp2_graph::PatchGrid;

use crate::{DepthPro2Config, KnownModelSpec, ModelCache, ReleasedVariant};

/// What a model is: its name, size and kind. Whether it is on disk, and any
/// job for it, belong to the model manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    /// Stable identifier.
    pub id: ModelId,
    /// Human-readable display name.
    pub name: String,
    /// Short description of speed and quality trade-offs.
    pub description: String,
    /// Approximate parameter count (for example `"24M"`).
    pub size_label: String,
    /// Size tier of the model.
    pub tier: ModelTier,
    /// Whether the model keeps temporal state between frames.
    pub streaming: bool,
}

/// Where the file of a model comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelOrigin {
    /// A file that the user configured. dp2 never downloads or removes it.
    File(PathBuf),
    /// A built-in model, which the model cache downloads from the Hugging
    /// Face Hub and can remove again.
    Hub(Box<KnownModelSpec>),
}

/// A Depth Pro 2 ONNX model that a daemon can select.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    /// What the model is.
    pub metadata: ModelMetadata,
    /// Where its file comes from.
    pub origin: ModelOrigin,
}

/// Registry of the Depth Pro 2 ONNX models that a daemon can select. Every
/// model is loaded with the same ONNX Runtime settings.
#[derive(Debug, Clone)]
pub struct ModelCatalog {
    entries: BTreeMap<ModelId, ModelEntry>,
    template: DepthPro2Config,
    migraphx_fp16_dir: Option<PathBuf>,
}

impl ModelCatalog {
    /// Creates an empty catalogue whose models load with the ONNX Runtime
    /// settings of `template`. Each model replaces `template.model_path`
    /// with its own file.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let catalog = ModelCatalog::new(DepthPro2Config::new(""));
    /// assert!(catalog.entries().is_empty());
    /// ```
    #[must_use]
    pub fn new(template: DepthPro2Config) -> Self {
        Self {
            entries: BTreeMap::new(),
            template,
            migraphx_fp16_dir: None,
        }
    }

    /// Registers the model file at `path` and returns its id: `id` when
    /// given, or else an id inferred from the file name. An entry with the
    /// same id is replaced.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ModelId, ModelTier};
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let mut catalog = ModelCatalog::new(DepthPro2Config::new(""));
    /// let id = catalog.register_file(None, "models/depthpro2-b-stream4.onnx".into());
    /// let metadata = &catalog.get(&id).expect("registered").metadata;
    /// assert_eq!(
    ///     (id, metadata.tier, metadata.size_label.as_str()),
    ///     (ModelId::new("b-stream4"), ModelTier::Base, "97M")
    /// );
    /// ```
    pub fn register_file(&mut self, id: Option<ModelId>, path: PathBuf) -> ModelId {
        let entry = file_entry(id, path);
        let id = entry.metadata.id.clone();
        self.entries.insert(id.clone(), entry);
        id
    }

    /// Registers each Depth Pro 2 `*.onnx` file in `dir`. A standalone focal
    /// length model is skipped. A missing directory adds nothing, so a
    /// socket-activated service can start before any model is downloaded.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let dir = tempfile::tempdir()?;
    /// std::fs::write(dir.path().join("depthpro2-s-stream4.onnx"), b"")?;
    /// std::fs::write(dir.path().join("depthpro2-b-stream4.onnx"), b"")?;
    /// let catalog = ModelCatalog::new(DepthPro2Config::new("")).with_directory(dir.path());
    /// assert_eq!(catalog.entries().len(), 2);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn with_directory(mut self, dir: &Path) -> Self {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return self;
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
            self.register_file(None, path);
        }
        self
    }

    /// Adds the built-in models of `cache` that are not already registered.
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
    /// let catalog = ModelCatalog::new(DepthPro2Config::new("")).with_cached_models(&cache);
    /// assert_eq!(catalog.entries().len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_cached_models<S>(mut self, cache: &ModelCache<S>) -> Self {
        for spec in cache.known_specs() {
            self.entries
                .entry(spec.id.clone())
                .or_insert_with(|| ModelEntry {
                    metadata: spec.metadata(),
                    origin: ModelOrigin::Hub(Box::new(spec.clone())),
                });
        }
        self
    }

    /// Returns the entry for `id`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ModelId;
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// let catalog = ModelCatalog::new(DepthPro2Config::new(""));
    /// assert_eq!(catalog.get(&ModelId::new("s")), None);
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
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    ///
    /// assert!(
    ///     ModelCatalog::new(DepthPro2Config::new(""))
    ///         .entries()
    ///         .is_empty()
    /// );
    /// ```
    #[must_use]
    pub fn entries(&self) -> Vec<&ModelEntry> {
        let mut entries: Vec<&ModelEntry> = self.entries.values().collect();
        entries.sort_by(|a, b| {
            let (a, b) = (&a.metadata, &b.metadata);
            (a.tier, a.streaming, &a.id).cmp(&(b.tier, b.streaming, &b.id))
        });
        entries
    }

    /// Returns the first model, in [`ModelCatalog::entries`] order, whose file
    /// is on disk. A built-in model counts when `cache` has a complete copy.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{DepthPro2Config, HfModelSource, ModelCache, ModelCatalog};
    ///
    /// let catalog = ModelCatalog::new(DepthPro2Config::new(""));
    /// assert_eq!(
    ///     catalog.first_local_id(None::<&ModelCache<HfModelSource>>),
    ///     None
    /// );
    /// ```
    #[must_use]
    pub fn first_local_id<S>(&self, cache: Option<&ModelCache<S>>) -> Option<ModelId> {
        self.entries()
            .into_iter()
            .find(|entry| match &entry.origin {
                ModelOrigin::File(path) => path.is_file(),
                ModelOrigin::Hub(spec) => {
                    cache.is_some_and(|cache| cache.cached_path(&spec.id).is_some())
                }
            })
            .map(|entry| entry.metadata.id.clone())
    }

    /// Uses the released mixed-precision ONNX files installed for `MIGraphX`.
    ///
    /// The directory comes from a package that selects a validated runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::{DepthPro2Config, ModelCatalog};
    /// let catalog = ModelCatalog::new(DepthPro2Config::new(""))
    ///     .with_migraphx_fp16_directory("/opt/dp2/models".into());
    /// assert!(catalog.entries().is_empty());
    /// ```
    #[must_use]
    pub fn with_migraphx_fp16_directory(mut self, directory: PathBuf) -> Self {
        self.migraphx_fp16_dir = Some(directory);
        self
    }

    pub(crate) fn released_variant<S>(
        &self,
        model: &ModelId,
        cache: &ModelCache<S>,
    ) -> Option<ReleasedVariant> {
        let directory = self.migraphx_fp16_dir.as_ref()?;
        let ModelOrigin::Hub(spec) = &self.get(model)?.origin else {
            return None;
        };
        if !cache.matches_pinned_revision(model) {
            return None;
        }

        let exported_grid = PatchGrid {
            rows: 30,
            columns: 40,
        };
        let wide_grid = exported_grid.fitted(1280, 720);
        let grids = match model.as_str() {
            "s-stream4" => vec![wide_grid],
            _ => return None,
        };
        let path = directory.join(&spec.filename);
        path.is_file().then_some(ReleasedVariant {
            path,
            provider: ExecutionProvider::Migraphx,
            exported_grid,
            validated_grids: grids,
        })
    }

    /// The configuration that loads the model file at `path`.
    pub(crate) fn config_for(&self, path: PathBuf) -> DepthPro2Config {
        DepthPro2Config {
            model_path: path,
            ..self.template.clone()
        }
    }
}

/// Describes the configured model file at `path`, inferring what it can from
/// the file name.
fn file_entry(id: Option<ModelId>, path: PathBuf) -> ModelEntry {
    let lower = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_ascii_lowercase();
    let id = id.unwrap_or_else(|| {
        let trimmed = lower
            .strip_prefix("depthpro2-")
            .or_else(|| lower.strip_prefix("depth-pro-2-"))
            .unwrap_or(&lower);
        ModelId::new(trimmed)
    });

    let (tier, streaming) = classify_model_stem(&lower);
    let (name, size_label, description) = tier_text(tier, streaming, id.as_str());
    ModelEntry {
        metadata: ModelMetadata {
            id,
            name,
            description,
            size_label,
            tier,
            streaming,
        },
        origin: ModelOrigin::File(path),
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

/// Returns the display name, parameter count and description for a tier.
fn tier_text(tier: ModelTier, streaming: bool, id: &str) -> (String, String, String) {
    let suffix = if streaming { " (Streaming)" } else { "" };
    let (letter, size_label, description) = match tier {
        ModelTier::Small => ("S", "24M", "Fast 24M-parameter Depth Pro 2 model"),
        ModelTier::Base => ("B", "97M", "Balanced 97M-parameter Depth Pro 2 model"),
        ModelTier::Large => ("L", "334M", "High-detail 334M-parameter Depth Pro 2 model"),
        ModelTier::Huge => (
            "H+",
            "872M",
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
    use crate::HfModelSource;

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
    fn with_directory_discovers_models_and_skips_standalone_focal() -> Result<(), std::io::Error> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("depthpro2-s-stream4.onnx"), b"stub")?;
        std::fs::write(dir.path().join("depthpro2-b.onnx"), b"stub")?;
        std::fs::write(dir.path().join("focal.onnx"), b"stub")?;
        std::fs::write(dir.path().join("README.txt"), b"ignore")?;

        let catalog = ModelCatalog::new(DepthPro2Config::new("")).with_directory(dir.path());
        let entries: Vec<(ModelId, ModelOrigin)> = catalog
            .entries()
            .into_iter()
            .map(|entry| (entry.metadata.id.clone(), entry.origin.clone()))
            .collect();
        assert_eq!(
            (
                entries,
                catalog.first_local_id(None::<&ModelCache<HfModelSource>>)
            ),
            (
                vec![
                    (
                        ModelId::new("s-stream4"),
                        ModelOrigin::File(dir.path().join("depthpro2-s-stream4.onnx"))
                    ),
                    (
                        ModelId::new("b"),
                        ModelOrigin::File(dir.path().join("depthpro2-b.onnx"))
                    ),
                ],
                Some(ModelId::new("s-stream4"))
            )
        );
        Ok(())
    }
}
