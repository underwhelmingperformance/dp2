// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use dp2_core::{Dimensions, ExecutionProvider, PciAddress};

use crate::provider_library::provider_libraries;

/// Hardware execution provider preference for ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProviderPreference {
    /// Try available GPU execution providers (CUDA, `MIGraphX`, `OpenVINO`,
    /// `WebGPU`, `CoreML`) in priority order and fall back to CPU
    /// automatically.
    #[default]
    Auto,
    /// Require the NVIDIA CUDA execution provider.
    Cuda,
    /// Require the AMD `MIGraphX` execution provider.
    Migraphx,
    /// Require the Intel `OpenVINO` execution provider.
    OpenVino,
    /// Require the cross-vendor `WebGPU` execution provider.
    WebGpu,
    /// Require the Apple `CoreML` execution provider.
    CoreMl,
    /// Force the CPU execution provider even when a GPU is available.
    Cpu,
}

impl ExecutionProviderPreference {
    /// The provider that the preference names, or `None` for
    /// [`ExecutionProviderPreference::Auto`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ExecutionProvider;
    /// use dp2_depth::ExecutionProviderPreference;
    ///
    /// assert_eq!(
    ///     ExecutionProviderPreference::Migraphx.named(),
    ///     Some(ExecutionProvider::Migraphx)
    /// );
    /// assert_eq!(ExecutionProviderPreference::Auto.named(), None);
    /// ```
    #[must_use]
    pub const fn named(self) -> Option<ExecutionProvider> {
        match self {
            Self::Auto => None,
            Self::Cuda => Some(ExecutionProvider::Cuda),
            Self::Migraphx => Some(ExecutionProvider::Migraphx),
            Self::OpenVino => Some(ExecutionProvider::OpenVino),
            Self::WebGpu => Some(ExecutionProvider::WebGpu),
            Self::CoreMl => Some(ExecutionProvider::CoreMl),
            Self::Cpu => Some(ExecutionProvider::Cpu),
        }
    }

    /// Every preference, in the order that help text lists them.
    pub const ALL: [Self; 7] = [
        Self::Auto,
        Self::Cuda,
        Self::Migraphx,
        Self::OpenVino,
        Self::WebGpu,
        Self::CoreMl,
        Self::Cpu,
    ];

    /// Returns the stable lowercase CLI and configuration name.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::ExecutionProviderPreference;
    ///
    /// assert_eq!(ExecutionProviderPreference::Auto.as_str(), "auto");
    /// assert_eq!(ExecutionProviderPreference::Cuda.as_str(), "cuda");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::Migraphx => "migraphx",
            Self::OpenVino => "openvino",
            Self::WebGpu => "webgpu",
            Self::CoreMl => "coreml",
            Self::Cpu => "cpu",
        }
    }
}

impl fmt::Display for ExecutionProviderPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<ExecutionProvider> for ExecutionProviderPreference {
    fn from(provider: ExecutionProvider) -> Self {
        match provider {
            ExecutionProvider::Cpu => Self::Cpu,
            ExecutionProvider::Cuda => Self::Cuda,
            ExecutionProvider::Migraphx => Self::Migraphx,
            ExecutionProvider::OpenVino => Self::OpenVino,
            ExecutionProvider::WebGpu => Self::WebGpu,
            ExecutionProvider::CoreMl => Self::CoreMl,
        }
    }
}

/// An execution provider name that dp2 does not know.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "unknown execution provider '{0}' (expected one of: {names})",
    names = ExecutionProviderPreference::ALL.map(ExecutionProviderPreference::as_str).join(", ")
)]
pub struct UnknownExecutionProvider(pub String);

/// Parses a preference by its [`ExecutionProviderPreference::as_str`] name,
/// ignoring case.
///
/// # Errors
///
/// Returns [`UnknownExecutionProvider`] for any other name.
///
/// # Examples
///
/// ```
/// use dp2_depth::{ExecutionProviderPreference, UnknownExecutionProvider};
///
/// assert_eq!("CUDA".parse(), Ok(ExecutionProviderPreference::Cuda));
/// assert_eq!(
///     "rocm".parse::<ExecutionProviderPreference>(),
///     Err(UnknownExecutionProvider("rocm".into()))
/// );
/// ```
impl FromStr for ExecutionProviderPreference {
    type Err = UnknownExecutionProvider;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let lower = raw.to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|preference| preference.as_str() == lower)
            .ok_or_else(|| UnknownExecutionProvider(raw.into()))
    }
}

/// The horizontal field of view, in degrees, that dp2 assumes for a camera
/// when nothing gives its focal length.
pub const DEFAULT_FOV_DEGREES: f32 = 60.0;

/// How horizontal focal length in pixels is determined for incoming video
/// frames.
#[derive(Debug, Clone, PartialEq)]
pub enum FocalLengthPolicy {
    /// Use a calibrated horizontal focal length in pixels for the input camera
    /// resolution.
    FixedPx(f32),
    /// Derive focal length from an assumed horizontal field of view in degrees.
    HorizontalFovDegrees(f32),
    /// Estimate focal length from the first frame using a Depth Pro 2 focal
    /// ONNX model.
    EstimateWithModel(PathBuf),
}

impl Default for FocalLengthPolicy {
    fn default() -> Self {
        Self::HorizontalFovDegrees(DEFAULT_FOV_DEGREES)
    }
}

/// Where a streaming session keeps its temporal state between frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StateMemory {
    /// In the memory of the device that runs the session, when the session
    /// can describe that memory. The provider then writes each frame's state
    /// where the next frame reads it. A session that cannot describe its
    /// device's memory keeps the state in host memory.
    #[default]
    Device,
    /// In host memory. ONNX Runtime copies the state from the device after
    /// every frame and back to the device before the next one.
    Host,
}

/// Which grid of patches the inference process gives a model that dp2 can
/// rewrite for another grid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelGrid {
    /// A grid of the frames' shape, so a picture is not squeezed into the
    /// shape that the model was exported with, and the model spends no
    /// tokens on resolution that the picture lacks.
    #[default]
    Fitted,
    /// The grid that the model was exported with, whatever the frames'
    /// shape.
    Exported,
}

/// A released model variant and the patch grids on which it was validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleasedVariant {
    /// Path to the mixed-precision ONNX file.
    pub path: PathBuf,
    /// Provider that was used to validate the variant.
    pub provider: ExecutionProvider,
    /// Grid in the released ONNX graph.
    pub exported_grid: dp2_graph::PatchGrid,
    /// Grids validated on this provider.
    pub validated_grids: Vec<dp2_graph::PatchGrid>,
}

impl ReleasedVariant {
    /// Returns the variant configuration for a validated provider and grid.
    ///
    /// ```
    /// use dp2_core::ExecutionProvider;
    /// use dp2_depth::{DepthPro2Config, ReleasedVariant};
    /// use dp2_graph::PatchGrid;
    /// let grid = PatchGrid {
    ///     rows: 30,
    ///     columns: 40,
    /// };
    /// let variant = ReleasedVariant {
    ///     path: "mixed.onnx".into(),
    ///     provider: ExecutionProvider::Migraphx,
    ///     exported_grid: grid,
    ///     validated_grids: vec![grid],
    /// };
    /// let mut original = DepthPro2Config::new("original.onnx");
    /// original.execution_provider = ExecutionProvider::Cpu.into();
    /// assert_eq!(variant.configuration(&original), None);
    /// ```
    #[must_use]
    pub fn configuration(&self, original: &DepthPro2Config) -> Option<DepthPro2Config> {
        let grid = match (original.grid, original.frames) {
            (ModelGrid::Fitted, Some(frames)) => {
                self.exported_grid.fitted(frames.width(), frames.height())
            }
            _ => self.exported_grid,
        };
        if !self.validated_grids.contains(&grid)
            || original
                .execution_provider
                .named()
                .is_some_and(|provider| provider != self.provider)
            || original.excluded_providers.contains(&self.provider)
        {
            return None;
        }
        Some(DepthPro2Config {
            model_path: self.path.clone(),
            execution_provider: self.provider.into(),
            released_variant: None,
            ..original.clone()
        })
    }
}

/// Configuration for [`crate::OnnxDepthPro2Estimator`].
#[derive(Debug, Clone, PartialEq)]
pub struct DepthPro2Config {
    /// Path to the Depth Pro 2 ONNX model file (single-frame, streaming, or
    /// auto-focal).
    pub model_path: PathBuf,
    /// Path to the ONNX Runtime shared library (`libonnxruntime.so` /
    /// `libonnxruntime.dylib`).
    ///
    /// When `None`, the platform default shared library name is loaded through
    /// the dynamic linker search path.
    pub ort_dylib_path: Option<PathBuf>,
    /// Policy for obtaining camera focal length when the depth graph expects
    /// `f_px`.
    pub focal_length: FocalLengthPolicy,
    /// Optional intra-op thread count passed to ONNX Runtime.
    pub intra_threads: Option<usize>,
    /// Hardware execution provider preference (`Auto` tries GPU providers
    /// before falling back to CPU).
    pub execution_provider: ExecutionProviderPreference,
    /// Execution provider plugin libraries to register with ONNX Runtime.
    /// Use `migraphx-ep=PATH` to register a `MIGraphX` library at any path.
    /// dp2 also registers the plugins that it knows when they are in the
    /// same directory as the ONNX Runtime library.
    pub provider_libraries: Vec<PathBuf>,
    /// A directory where execution providers keep the models that they
    /// compile, so a model compiles once rather than at every load.
    pub compiled_model_dir: Option<PathBuf>,
    /// The PCI address of the GPU that should run the model, which is the
    /// GPU that dp2-gpu opened. `None` asks dp2-gpu when the session loads.
    pub gpu_address: Option<PciAddress>,
    /// Providers that `Auto` skips, because they failed with this model
    /// before. The CPU provider is never skipped.
    pub excluded_providers: Vec<ExecutionProvider>,
    /// Where a streaming graph's temporal state stays between frames.
    pub state_memory: StateMemory,
    /// Which grid of patches the model gets.
    pub grid: ModelGrid,
    /// The size of the frames that the session will estimate, when the
    /// caller knows it before the model loads. With [`ModelGrid::Fitted`]
    /// the inference process then loads the model for a grid of that shape
    /// at once. A session in this process keeps the exported grid.
    pub frames: Option<Dimensions>,
    /// Released mixed-precision file for a matching provider and patch grid.
    pub released_variant: Option<ReleasedVariant>,
}

impl DepthPro2Config {
    /// Returns the configured plugin library paths for filesystem access.
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use dp2_depth::DepthPro2Config;
    ///
    /// let mut config = DepthPro2Config::new("depth.onnx");
    /// config.provider_libraries = vec!["migraphx-ep=/opt/amd.so".into(), "/opt/webgpu.so".into()];
    /// assert!(
    ///     config
    ///         .provider_library_paths()
    ///         .eq([Path::new("/opt/amd.so"), Path::new("/opt/webgpu.so")])
    /// );
    /// ```
    pub fn provider_library_paths(&self) -> impl Iterator<Item = &Path> {
        self.provider_libraries
            .iter()
            .map(|entry| crate::provider_library::split_registration(entry).1)
    }

    /// Creates a configuration pointing at `model_path` with default
    /// focal-length, thread, and execution-provider settings.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::PathBuf;
    ///
    /// use dp2_depth::{DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy};
    ///
    /// let cfg = DepthPro2Config::new("models/model_stream4.onnx");
    /// assert_eq!(cfg.model_path, PathBuf::from("models/model_stream4.onnx"));
    /// assert_eq!(
    ///     cfg.focal_length,
    ///     FocalLengthPolicy::HorizontalFovDegrees(60.0)
    /// );
    /// assert_eq!(cfg.execution_provider, ExecutionProviderPreference::Auto);
    /// ```
    #[must_use]
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            ort_dylib_path: None,
            focal_length: FocalLengthPolicy::default(),
            intra_threads: None,
            execution_provider: ExecutionProviderPreference::Auto,
            provider_libraries: Vec::new(),
            compiled_model_dir: None,
            gpu_address: None,
            excluded_providers: Vec::new(),
            state_memory: StateMemory::default(),
            grid: ModelGrid::default(),
            frames: None,
            released_variant: None,
        }
    }

    /// The configured and discovered provider libraries that dp2 tries to load.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::DepthPro2Config;
    ///
    /// let mut config = DepthPro2Config::new("model.onnx");
    /// config.provider_libraries.push("webgpu.so".into());
    /// assert_eq!(
    ///     config.resolved_provider_libraries(),
    ///     config.provider_libraries
    /// );
    /// ```
    #[must_use]
    pub fn resolved_provider_libraries(&self) -> Vec<PathBuf> {
        let runtime = self
            .ort_dylib_path
            .as_deref()
            .unwrap_or_else(|| Path::new(default_ort_dylib_name()));
        provider_libraries(&self.provider_libraries, runtime, Path::is_file)
            .into_iter()
            .map(|library| library.path)
            .collect()
    }
}

/// Returns the default ONNX Runtime shared library filename for the target
/// operating system.
#[must_use]
pub(crate) const fn default_ort_dylib_name() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime.dylib"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "libonnxruntime.so"
    }
}

#[cfg(test)]
mod tests {
    use dp2_graph::PatchGrid;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::validated(ExecutionProviderPreference::Auto, 720, vec![], true)]
    #[case::requested(ExecutionProviderPreference::Migraphx, 720, vec![], true)]
    #[case::another_provider(ExecutionProviderPreference::Cpu, 720, vec![], false)]
    #[case::another_grid(ExecutionProviderPreference::Auto, 960, vec![], false)]
    #[case::excluded(ExecutionProviderPreference::Auto, 720, vec![ExecutionProvider::Migraphx], false)]
    fn a_released_variant_requires_a_validated_provider_and_grid(
        #[case] provider: ExecutionProviderPreference,
        #[case] height: u32,
        #[case] excluded_providers: Vec<ExecutionProvider>,
        #[case] matches: bool,
    ) -> Result<(), dp2_core::FrameError> {
        let variant = ReleasedVariant {
            path: "half-precision.onnx".into(),
            provider: ExecutionProvider::Migraphx,
            exported_grid: PatchGrid {
                rows: 30,
                columns: 40,
            },
            validated_grids: vec![PatchGrid {
                rows: 22,
                columns: 40,
            }],
        };
        let original = DepthPro2Config {
            execution_provider: provider,
            frames: Some(Dimensions::new(1280, height)?),
            excluded_providers,
            released_variant: Some(variant.clone()),
            ..DepthPro2Config::new("full-precision.onnx")
        };

        assert_eq!(
            variant.configuration(&original),
            matches.then(|| DepthPro2Config {
                model_path: "half-precision.onnx".into(),
                execution_provider: ExecutionProviderPreference::Migraphx,
                released_variant: None,
                ..original.clone()
            })
        );
        Ok(())
    }
}
