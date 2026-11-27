// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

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

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::VariantCheck;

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
