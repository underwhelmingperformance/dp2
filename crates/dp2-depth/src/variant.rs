// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{path::Path, sync::Arc, time::Duration};

use dp2_core::{DepthError, ExecutionProvider, VideoFrame};
use serde::{Deserialize, Serialize};

use crate::DepthPro2Config;

/// The version of dp2's conversion and validation of model variants.
/// A different version requires a new conversion and check.
pub(crate) const CONVERSION_VERSION: u32 = 4;

/// A kind of file that dp2 derives from a model for a kind of backend, as
/// `docs/model-variants.md` describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariantKind {
    /// A half-precision copy with selected single-precision nodes.
    HalfPrecision,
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
            ExecutionProvider::Cuda | ExecutionProvider::Migraphx | ExecutionProvider::WebGpu => {
                Some(Self::HalfPrecision)
            }
            ExecutionProvider::Cpu | ExecutionProvider::OpenVino | ExecutionProvider::CoreMl => {
                None
            }
        }
    }
}

/// How a variant compares with the original model for accuracy and speed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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
    /// The variant's median inference time exceeds 90% of the original's.
    TooSlow {
        /// The original model's median inference time on the backend.
        original_median: Duration,
        /// The variant's median inference time on the same backend.
        variant_median: Duration,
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
        let pixels = reference
            .iter()
            .zip(variant)
            .filter(|(expected, actual)| !expected.is_finite() || !actual.is_finite())
            .count();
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

    /// Requires a reduction of at least 10% in median inference time after
    /// an accuracy check passes. Both timings must come from the same provider.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_depth::VariantCheck;
    ///
    /// let check = VariantCheck::compare(&[4.0], &[4.0]);
    /// assert!(
    ///     check
    ///         .requiring_speed(Duration::from_millis(100), Duration::from_millis(90))
    ///         .passed()
    /// );
    /// ```
    #[must_use]
    pub const fn requiring_speed(
        self,
        original_median: Duration,
        variant_median: Duration,
    ) -> Self {
        let original = original_median.as_nanos();
        if self.passed() && (original == 0 || variant_median.as_nanos() * 10 > original * 9) {
            return Self::TooSlow {
                original_median,
                variant_median,
            };
        }
        self
    }

    /// Whether the checks performed so far passed.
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

/// The median inference times that a variant's speed check measured on the
/// backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantSpeed {
    /// The original model's median inference time.
    pub original_median: Duration,
    /// The variant's median inference time.
    pub variant_median: Duration,
}

/// The result of [`VariantMaker::make`].
#[derive(Debug, Clone, PartialEq)]
pub enum VariantOutcome {
    /// The variant passed its checks, and it keeps these nodes in single
    /// precision.
    Passed {
        /// The nodes that the variant keeps in single precision.
        single_precision: Vec<String>,
        /// The speeds that the check compared.
        speed: VariantSpeed,
    },
    /// The variant failed its check on the backend.
    Rejected(VariantCheck),
}

/// Dependency-injection port for making and checking variants of a model, as
/// `docs/model-variants.md` describes.
pub trait VariantMaker: Send + Sync + 'static {
    /// Makes the variant of `kind` of the model that `config` describes,
    /// calibrated on `frames` from the current input, writes it to `output`,
    /// and checks it with `config`'s execution provider. The maker compares
    /// depth with the original on the CPU and speed with the original on the
    /// chosen provider. The manager calls it on a blocking thread.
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
    use std::time::Duration;

    use dp2_core::ExecutionProvider;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{VariantCheck, VariantKind};

    #[rstest]
    #[case::cuda(ExecutionProvider::Cuda, Some(VariantKind::HalfPrecision))]
    #[case::migraphx(ExecutionProvider::Migraphx, Some(VariantKind::HalfPrecision))]
    #[case::webgpu(ExecutionProvider::WebGpu, Some(VariantKind::HalfPrecision))]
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
    #[case::reference_not_finite(&[f32::INFINITY, f32::NAN, 4.0], &[4.0, 4.0, 4.0], VariantCheck::NonFinite { pixels: 2 })]
    #[case::different_sizes(&[4.0, 4.0], &[4.0], VariantCheck::SizeMismatch { reference: 2, variant: 1 })]
    fn a_variant_must_stay_finite_and_close(
        #[case] reference: &[f32],
        #[case] variant: &[f32],
        #[case] check: VariantCheck,
    ) {
        assert_eq!(VariantCheck::compare(reference, variant), check);
    }

    #[rstest]
    #[case::margin(90, true)]
    #[case::below_margin(91, false)]
    #[case::equal(100, false)]
    #[case::slower(110, false)]
    fn a_variant_must_reduce_median_time_by_at_least_ten_percent(
        #[case] variant_ms: u64,
        #[case] passes: bool,
    ) {
        let accuracy = VariantCheck::Passed {
            mean_relative_difference: 0.0,
        };
        let original_median = Duration::from_millis(100);
        let variant_median = Duration::from_millis(variant_ms);
        let expected = if passes {
            accuracy
        } else {
            VariantCheck::TooSlow {
                original_median,
                variant_median,
            }
        };
        assert_eq!(
            accuracy.requiring_speed(original_median, variant_median),
            expected
        );
    }
}
