// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{path::Path, sync::Arc};

use dp2_core::{DepthError, ExecutionProvider, VideoFrame};
use serde::{Deserialize, Serialize};

use crate::DepthPro2Config;

/// The version of dp2's conversion of models to variants. A change to the
/// conversion in dp2-graph increases it, and variants that an older version
/// made are made again.
pub const CONVERSION_VERSION: u32 = 1;

/// A kind of file that dp2 derives from a model for a kind of backend, as
/// `docs/model-variants.md` describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariantKind {
    /// A half-precision copy with calibrated single-precision nodes.
    HalfPrecision,
    /// A half-precision copy that also keeps `Conv`, `Gemm` and `MatMul` in
    /// single precision for WebGPU.
    WebGpuHalfPrecision,
}

impl VariantKind {
    /// The part of a variant's file name that tells its kind.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::VariantKind;
    ///
    /// assert_eq!(VariantKind::HalfPrecision.file_suffix(), "fp16");
    /// ```
    #[must_use]
    pub const fn file_suffix(self) -> &'static str {
        match self {
            Self::HalfPrecision => "fp16",
            Self::WebGpuHalfPrecision => "fp16-webgpu",
        }
    }

    /// The operators that this kind keeps in single precision in addition
    /// to the nodes selected by calibration.
    ///
    /// # Examples
    /// ```
    /// use dp2_depth::VariantKind;
    ///
    /// assert_eq!(
    ///     VariantKind::WebGpuHalfPrecision.single_precision_operators(),
    ///     &["Conv", "Gemm", "MatMul"],
    /// );
    /// ```
    #[must_use]
    pub const fn single_precision_operators(self) -> &'static [&'static str] {
        match self {
            Self::HalfPrecision => &[],
            Self::WebGpuHalfPrecision => &["Conv", "Gemm", "MatMul"],
        }
    }

    /// The kind of variant that `provider` runs faster than the
    /// single-precision model, or `None` when the provider gains nothing from
    /// one, as the CPU providers do.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ExecutionProvider;
    /// use dp2_depth::VariantKind;
    ///
    /// assert_eq!(
    ///     VariantKind::for_provider(ExecutionProvider::Migraphx),
    ///     Some(VariantKind::HalfPrecision)
    /// );
    /// assert_eq!(VariantKind::for_provider(ExecutionProvider::Cpu), None);
    /// ```
    #[must_use]
    pub const fn for_provider(provider: ExecutionProvider) -> Option<Self> {
        match provider {
            ExecutionProvider::Cuda | ExecutionProvider::Migraphx => Some(Self::HalfPrecision),
            ExecutionProvider::WebGpu => Some(Self::WebGpuHalfPrecision),
            ExecutionProvider::Cpu | ExecutionProvider::OpenVino | ExecutionProvider::CoreMl => {
                None
            }
        }
    }
}

/// How the depth from a model variant compares with the depth from the
/// single-precision model on the CPU, over the same frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VariantCheck {
    /// Every pixel is finite, and the mean relative difference is below
    /// [`VariantCheck::LIMIT`].
    Passed {
        /// The mean of each pixel's relative difference.
        mean_relative_difference: f64,
    },
    /// Some pixels are infinite or not a number.
    NonFinite {
        /// The number of such pixels.
        pixels: usize,
    },
    /// The mean relative difference is [`VariantCheck::LIMIT`] or more.
    TooDifferent {
        /// The mean of each pixel's relative difference.
        mean_relative_difference: f64,
    },
    /// The two depth maps have different numbers of pixels.
    SizeMismatch {
        /// The number of pixels in the reference.
        reference: usize,
        /// The number of pixels from the variant.
        variant: usize,
    },
}

impl VariantCheck {
    /// The largest mean relative difference that a variant may have.
    pub const LIMIT: f64 = 0.01;

    /// Compares the depth from a variant with the reference depth, both in
    /// metres and pixel by pixel.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::VariantCheck;
    ///
    /// let check = VariantCheck::compare(&[4.0, 2.0], &[4.0, 2.0]);
    /// assert!(check.passed());
    /// ```
    #[must_use]
    pub fn compare(reference: &[f32], variant: &[f32]) -> Self {
        if reference.len() != variant.len() {
            return Self::SizeMismatch {
                reference: reference.len(),
                variant: variant.len(),
            };
        }
        let pixels = variant.iter().filter(|depth| !depth.is_finite()).count();
        if pixels > 0 {
            return Self::NonFinite { pixels };
        }
        let total: f64 = reference
            .iter()
            .zip(variant)
            .map(|(&expected, &actual)| {
                let expected = f64::from(expected);
                (f64::from(actual) - expected).abs() / expected.abs().max(f64::MIN_POSITIVE)
            })
            .sum();
        #[expect(
            clippy::cast_precision_loss,
            reason = "a depth map has far fewer pixels than f64 represents exactly"
        )]
        let mean_relative_difference = total / reference.len().max(1) as f64;
        if mean_relative_difference >= Self::LIMIT {
            return Self::TooDifferent {
                mean_relative_difference,
            };
        }
        Self::Passed {
            mean_relative_difference,
        }
    }

    /// Whether a backend may use the variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_depth::VariantCheck;
    ///
    /// assert!(!VariantCheck::compare(&[4.0], &[f32::NAN]).passed());
    /// ```
    #[must_use]
    pub const fn passed(&self) -> bool {
        matches!(self, Self::Passed { .. })
    }
}

/// The versions of the software that a variant's check depends on, such as
/// ONNX Runtime, the provider's plugin and the GPU driver.
/// [`VariantMaker::environment`] composes them into one string. A check under
/// a different string does not count, so new software checks the variant
/// again.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CheckEnvironment(pub String);

/// The result of [`VariantMaker::make`].
#[derive(Debug, Clone, PartialEq)]
pub enum VariantOutcome {
    /// The variant passed its check.
    Passed {
        /// The node names and operator types that the variant keeps in single
        /// precision.
        single_precision: Vec<String>,
    },
    /// The variant failed its check on the backend.
    Rejected(VariantCheck),
}

/// Dependency-injection port for making and checking variants of a model, as
/// `docs/model-variants.md` describes.
pub trait VariantMaker: Send + Sync + 'static {
    /// Makes the variant of `kind` of the model that `config` describes,
    /// calibrated on `frames` from the current input, writes it to `output`,
    /// and checks it with `config`'s execution provider against the model on
    /// the CPU. This takes seconds, so the manager calls it on a blocking
    /// thread.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError`] when a step cannot run.
    fn make(
        &self,
        config: &DepthPro2Config,
        kind: VariantKind,
        frames: &[Arc<VideoFrame>],
        output: &Path,
    ) -> Result<VariantOutcome, DepthError>;

    /// The software that a check of a variant with `config` would run on.
    fn environment(&self, config: &DepthPro2Config) -> CheckEnvironment;
}

#[cfg(test)]
mod tests {
    use dp2_core::ExecutionProvider;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{VariantCheck, VariantKind};

    #[rstest]
    #[case::cuda(ExecutionProvider::Cuda, Some(VariantKind::HalfPrecision))]
    #[case::migraphx(ExecutionProvider::Migraphx, Some(VariantKind::HalfPrecision))]
    #[case::webgpu(ExecutionProvider::WebGpu, Some(VariantKind::WebGpuHalfPrecision))]
    #[case::cpu(ExecutionProvider::Cpu, None)]
    #[case::openvino(ExecutionProvider::OpenVino, None)]
    #[case::coreml(ExecutionProvider::CoreMl, None)]
    fn gpu_providers_use_the_half_precision_variant(
        #[case] provider: ExecutionProvider,
        #[case] kind: Option<VariantKind>,
    ) {
        assert_eq!(VariantKind::for_provider(provider), kind);
    }

    #[rstest]
    #[case::identical(&[4.0, 2.0], &[4.0, 2.0], VariantCheck::Passed { mean_relative_difference: 0.0 })]
    #[case::within_the_limit(
        &[4.0, 4.0],
        &[4.031_25, 3.968_75],
        VariantCheck::Passed { mean_relative_difference: 0.007_812_5 }
    )]
    #[case::beyond_the_limit(
        &[4.0, 4.0],
        &[4.062_5, 3.937_5],
        VariantCheck::TooDifferent { mean_relative_difference: 0.015_625 }
    )]
    #[case::not_finite(&[4.0, 4.0, 4.0], &[f32::NAN, f32::INFINITY, 4.0], VariantCheck::NonFinite { pixels: 2 })]
    #[case::different_sizes(&[4.0, 4.0], &[4.0], VariantCheck::SizeMismatch { reference: 2, variant: 1 })]
    fn a_variant_must_stay_finite_and_close(
        #[case] reference: &[f32],
        #[case] variant: &[f32],
        #[case] check: VariantCheck,
    ) {
        assert_eq!(VariantCheck::compare(reference, variant), check);
    }
}
