// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, path::PathBuf, str::FromStr};

/// Hardware execution provider preference for ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProviderPreference {
    /// Try available GPU execution providers (CUDA, `ROCm`, `MIGraphX`,
    /// `OpenVINO`, `WebGPU`, `CoreML`) in priority order and fall back to CPU
    /// automatically.
    #[default]
    Auto,
    /// Require the NVIDIA CUDA execution provider.
    Cuda,
    /// Require the AMD `ROCm` execution provider.
    Rocm,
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
            Self::Rocm => "rocm",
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

impl FromStr for ExecutionProviderPreference {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda),
            "rocm" => Ok(Self::Rocm),
            "migraphx" => Ok(Self::Migraphx),
            "openvino" => Ok(Self::OpenVino),
            "webgpu" => Ok(Self::WebGpu),
            "coreml" => Ok(Self::CoreMl),
            "cpu" => Ok(Self::Cpu),
            _ => Err(format!(
                "unknown execution provider '{raw}' (expected auto, cuda, rocm, migraphx, openvino, webgpu, coreml, or cpu)"
            )),
        }
    }
}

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
        Self::HorizontalFovDegrees(60.0)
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
}

impl DepthPro2Config {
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
        }
    }
}

/// Returns the default ONNX Runtime shared library filename for the target
/// operating system.
///
/// # Examples
///
/// ```
/// use dp2_depth::default_ort_dylib_name;
///
/// let name = default_ort_dylib_name();
/// assert!(name.contains("onnxruntime"));
/// ```
#[must_use]
pub const fn default_ort_dylib_name() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime.dylib"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "libonnxruntime.so"
    }
}
