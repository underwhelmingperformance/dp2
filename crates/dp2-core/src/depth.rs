// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::{DepthError, Dimensions, depth_resize::resize_depth_bilinear};

/// Validated inclusive metric depth range in metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DepthBounds")]
pub struct DepthRange {
    min_meters: f32,
    max_meters: f32,
}

/// The bounds of a [`DepthRange`] before they are checked.
#[derive(Deserialize)]
struct DepthBounds {
    min_meters: f32,
    max_meters: f32,
}

impl TryFrom<DepthBounds> for DepthRange {
    type Error = DepthError;

    fn try_from(bounds: DepthBounds) -> Result<Self, Self::Error> {
        Self::new(bounds.min_meters, bounds.max_meters)
    }
}

impl DepthRange {
    /// Creates a validated metric depth range where `0 < min_meters <
    /// max_meters`.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::InvalidRange`] if either bound is non-finite,
    /// non-positive, or if `min_meters >= max_meters`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthRange;
    ///
    /// let range = DepthRange::new(0.5, 10.0)?;
    /// assert_eq!(range.min_meters(), 0.5);
    /// assert_eq!(range.max_meters(), 10.0);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    pub fn new(min_meters: f32, max_meters: f32) -> Result<Self, DepthError> {
        if !min_meters.is_finite()
            || !max_meters.is_finite()
            || min_meters <= 0.0
            || max_meters <= min_meters
        {
            return Err(DepthError::InvalidRange {
                min_meters,
                max_meters,
            });
        }

        Ok(Self {
            min_meters,
            max_meters,
        })
    }

    /// Returns the near bound in metres.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthRange;
    ///
    /// let range = DepthRange::new(0.25, 5.0)?;
    /// assert_eq!(range.min_meters(), 0.25);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub const fn min_meters(self) -> f32 {
        self.min_meters
    }

    /// Returns the far bound in metres.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthRange;
    ///
    /// let range = DepthRange::new(0.25, 5.0)?;
    /// assert_eq!(range.max_meters(), 5.0);
    /// # Ok::<(), dp2_core::DepthError>(())
    /// ```
    #[must_use]
    pub const fn max_meters(self) -> f32 {
        self.max_meters
    }
}

/// The latest copy of a depth map's values at another size. Clones of the
/// map share it. It does not take part in comparisons, because it only
/// repeats what the map's own values say.
#[derive(Debug, Clone, Default)]
struct ResizedValues(Arc<Mutex<Option<Resized>>>);

/// A depth map's values at `dimensions`.
#[derive(Debug)]
struct Resized {
    dimensions: Dimensions,
    values: Arc<[f32]>,
}

impl PartialEq for ResizedValues {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Per-pixel metric depth estimate in metres along the camera viewing
/// direction. An estimator returns the map at the size of its model's
/// input, which can differ from the size of the frame that the map
/// describes.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthMap {
    dimensions: Dimensions,
    values_meters: Arc<[f32]>,
    focal_length_px: f32,
    frame_sequence: Option<u64>,
    resized: ResizedValues,
}

impl DepthMap {
    /// Creates a validated metric depth map.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::LengthMismatch`] if `values_meters.len()` does not
    /// equal `dimensions.pixel_count()`, or
    /// [`DepthError::InvalidFocalLength`] if `focal_length_px` is not
    /// finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let dims = Dimensions::new(2, 1)?;
    /// let depth = DepthMap::new(dims, vec![1.0, 2.0], 500.0)?;
    /// assert_eq!(depth.focal_length_px(), 500.0);
    /// assert_eq!(depth.values_meters(), &[1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        dimensions: Dimensions,
        values_meters: Vec<f32>,
        focal_length_px: f32,
    ) -> Result<Self, DepthError> {
        Self::from_shared(dimensions, values_meters.into(), focal_length_px)
    }

    /// Creates a validated metric depth map from values that are already
    /// shared, which the map uses where they are. [`DepthMap::new`] copies
    /// its values once.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DepthMap::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let values: Arc<[f32]> = Arc::from([1.0_f32, 2.0]);
    /// let depth = DepthMap::from_shared(Dimensions::new(2, 1)?, values, 500.0)?;
    /// assert_eq!(depth.values_meters(), &[1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_shared(
        dimensions: Dimensions,
        values_meters: Arc<[f32]>,
        focal_length_px: f32,
    ) -> Result<Self, DepthError> {
        let expected = dimensions.pixel_count();
        if values_meters.len() != expected {
            return Err(DepthError::LengthMismatch {
                actual: values_meters.len(),
                expected,
            });
        }

        if !focal_length_px.is_finite() || focal_length_px <= 0.0 {
            return Err(DepthError::InvalidFocalLength { focal_length_px });
        }

        Ok(Self {
            dimensions,
            values_meters,
            focal_length_px,
            frame_sequence: None,
            resized: ResizedValues::default(),
        })
    }

    /// A depth map in which no depth is known. It has one infinite value,
    /// which an effect resizes to its frame like any other map.
    ///
    /// The built-in effects treat a pixel without a known depth as
    /// background. A frame processed with this map therefore shows the
    /// effect with nothing in the foreground: a background blur blurs the
    /// whole picture, and a background replacement shows only its backdrop.
    /// The pipeline uses this map until the estimator has finished a map of
    /// its own, so the camera delivers frames while a model loads and never
    /// shows what the effect is meant to hide.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthMap;
    ///
    /// let unknown = DepthMap::unknown();
    /// assert_eq!(unknown.values_meters(), [f32::INFINITY]);
    /// assert_eq!(unknown.finite_bounds(), None);
    /// ```
    #[must_use]
    pub fn unknown() -> Self {
        Self {
            dimensions: Dimensions::ONE,
            values_meters: Arc::new([f32::INFINITY]),
            focal_length_px: 1.0,
            frame_sequence: None,
            resized: ResizedValues::default(),
        }
    }

    /// Records that the map describes the frame with the sequence number
    /// `sequence`. The pipeline applies a map to later frames too, and an
    /// effect that follows the motion between the two frames needs to know
    /// which frame the map came from.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let map = DepthMap::new(Dimensions::new(1, 1)?, vec![2.0], 500.0)?;
    /// assert_eq!(map.frame_sequence(), None);
    /// assert_eq!(map.describing(7).frame_sequence(), Some(7));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn describing(mut self, sequence: u64) -> Self {
        self.frame_sequence = Some(sequence);
        self
    }

    /// The sequence number of the frame that the map describes, when the
    /// map's maker recorded it with [`DepthMap::describing`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let map = DepthMap::new(Dimensions::new(1, 1)?, vec![2.0], 500.0)?.describing(3);
    /// assert_eq!(map.frame_sequence(), Some(3));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn frame_sequence(&self) -> Option<u64> {
        self.frame_sequence
    }

    /// A map of the same size and focal length with other values. The
    /// caller passes one value for each pixel.
    pub(crate) fn with_values(&self, values_meters: Vec<f32>) -> Self {
        debug_assert_eq!(values_meters.len(), self.dimensions.pixel_count());
        Self {
            dimensions: self.dimensions,
            values_meters: values_meters.into(),
            focal_length_px: self.focal_length_px,
            frame_sequence: self.frame_sequence,
            resized: ResizedValues::default(),
        }
    }

    /// Returns the map at `dimensions`, resized with bilinear interpolation.
    /// The map keeps the latest resized copy, so the frames that use one
    /// depth map resize it once. At the map's own dimensions this is a clone.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let map = DepthMap::new(Dimensions::new(2, 1)?, vec![1.0, 3.0], 500.0)?;
    /// let frame_sized = map.at(Dimensions::new(4, 1)?);
    /// assert_eq!(frame_sized.values_meters(), [1.0, 1.5, 2.5, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn at(&self, dimensions: Dimensions) -> Self {
        if dimensions == self.dimensions {
            return self.clone();
        }
        let mut resized = self
            .resized
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let values_meters = match &*resized {
            Some(cached) if cached.dimensions == dimensions => Arc::clone(&cached.values),
            _ => {
                let values: Arc<[f32]> =
                    resize_depth_bilinear(&self.values_meters, self.dimensions, dimensions).into();
                *resized = Some(Resized {
                    dimensions,
                    values: Arc::clone(&values),
                });
                values
            }
        };
        Self {
            dimensions,
            values_meters,
            focal_length_px: self.focal_length_px,
            frame_sequence: self.frame_sequence,
            resized: ResizedValues::default(),
        }
    }

    /// Returns the dimensions of the depth map.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let dims = Dimensions::new(2, 2)?;
    /// let depth = DepthMap::new(dims, vec![1.0; 4], 500.0)?;
    /// assert_eq!(depth.dimensions(), dims);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// Returns the row-major metric depth values in metres.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let dims = Dimensions::new(2, 1)?;
    /// let depth = DepthMap::new(dims, vec![1.5, 3.0], 500.0)?;
    /// assert_eq!(depth.values_meters(), &[1.5, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn values_meters(&self) -> &[f32] {
        &self.values_meters
    }

    /// Whether `other` is a clone of this map, so the two share their values.
    /// A map with equal values that was created separately does not share
    /// them. A GPU pass keeps a clone of the map that it uploaded, and uploads
    /// a map only when it does not share that clone's values.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let dims = Dimensions::new(2, 1)?;
    /// let depth = DepthMap::new(dims, vec![1.5, 3.0], 500.0)?;
    /// let equal = DepthMap::new(dims, vec![1.5, 3.0], 500.0)?;
    /// assert!(depth.shares_values_with(&depth.clone()));
    /// assert!(!depth.shares_values_with(&equal));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn shares_values_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.values_meters, &other.values_meters)
    }

    /// Returns the horizontal focal length, in pixels of the frame that this
    /// depth map describes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let dims = Dimensions::new(1, 1)?;
    /// let depth = DepthMap::new(dims, vec![2.0], 612.5)?;
    /// assert_eq!(depth.focal_length_px(), 612.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn focal_length_px(&self) -> f32 {
        self.focal_length_px
    }

    /// Returns the minimum and maximum finite positive depth values in metres,
    /// if any exist.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, Dimensions};
    ///
    /// let dims = Dimensions::new(3, 1)?;
    /// let depth = DepthMap::new(dims, vec![1.0, f32::INFINITY, 4.0], 500.0)?;
    /// assert_eq!(depth.finite_bounds(), Some((1.0, 4.0)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn finite_bounds(&self) -> Option<(f32, f32)> {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;

        for &d in self.values_meters.iter() {
            if d.is_finite() && d > 0.0 {
                min_v = min_v.min(d);
                max_v = max_v.max(d);
            }
        }

        if min_v.is_finite() && max_v.is_finite() {
            Some((min_v, max_v))
        } else {
            None
        }
    }

    /// Normalises inverse depth (`1 / depth`) into `[0.0, 1.0]`, where `1.0` is
    /// nearest and `0.0` is farthest (including infinite or invalid sky
    /// pixels).
    ///
    /// When `range` is `None`, bounds are derived from the finite positive
    /// depths in this map.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthMap, DepthRange, Dimensions};
    ///
    /// let dims = Dimensions::new(3, 1)?;
    /// let depth = DepthMap::new(dims, vec![1.0, 2.0, f32::INFINITY], 500.0)?;
    /// let range = DepthRange::new(1.0, 4.0)?;
    /// let norm = depth.normalised_inverse_depth(Some(range));
    /// assert!((norm[0] - 1.0).abs() < 1e-6);
    /// assert!((norm[1] - (1.0 / 3.0)).abs() < 1e-6);
    /// assert_eq!(norm[2], 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn normalised_inverse_depth(&self, range: Option<DepthRange>) -> Vec<f32> {
        let (inv_min, inv_max) = match range {
            Some(r) => (1.0 / r.max_meters(), 1.0 / r.min_meters()),
            None => match self.finite_bounds() {
                Some((min_d, max_d)) => (1.0 / max_d, 1.0 / min_d),
                None => return vec![0.0; self.values_meters.len()],
            },
        };

        let span = inv_max - inv_min;
        if span <= f32::EPSILON {
            return self
                .values_meters
                .iter()
                .map(|&d| if d.is_finite() && d > 0.0 { 0.5 } else { 0.0 })
                .collect();
        }

        self.values_meters
            .iter()
            .map(|&d| {
                if !d.is_finite() || d <= 0.0 {
                    return 0.0;
                }
                ((1.0 / d - inv_min) / span).clamp(0.0, 1.0)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[test]
    fn only_clones_share_their_values() -> Result<(), Box<dyn std::error::Error>> {
        let dimensions = Dimensions::new(2, 1)?;
        let map = DepthMap::new(dimensions, vec![1.0, 2.0], 500.0)?;
        let equal = DepthMap::new(dimensions, vec![1.0, 2.0], 500.0)?;

        assert_eq!(
            (
                map.shares_values_with(&map.clone()),
                map.shares_values_with(&equal),
                map == equal
            ),
            (true, false, true)
        );
        Ok(())
    }

    #[test]
    fn a_map_uses_shared_values_where_they_are() -> Result<(), Box<dyn std::error::Error>> {
        let values: Arc<[f32]> = Arc::from([1.5_f32, 3.0]);

        let map = DepthMap::from_shared(Dimensions::new(2, 1)?, Arc::clone(&values), 500.0)?;

        assert!(std::ptr::eq(map.values_meters(), &raw const *values));
        Ok(())
    }

    #[test]
    fn a_map_at_another_size_is_resized_once() -> Result<(), Box<dyn std::error::Error>> {
        let native = Dimensions::new(2, 1)?;
        let frame = Dimensions::new(4, 1)?;
        let map = DepthMap::new(native, vec![1.0, 3.0], 500.0)?;

        let resized = map.at(frame);
        let again = map.clone().at(frame);

        assert_eq!(
            (
                resized.clone(),
                resized.shares_values_with(&again),
                map.at(native).shares_values_with(&map),
            ),
            (
                DepthMap::new(
                    frame,
                    crate::depth_resize::resize_depth_bilinear(&[1.0, 3.0], native, frame),
                    500.0
                )?,
                true,
                true,
            )
        );
        Ok(())
    }

    #[test]
    fn deserialising_checks_the_range() -> Result<(), serde_json::Error> {
        let parsed = (
            serde_json::from_str::<DepthRange>(r#"{"min_meters": 0.5, "max_meters": 8.0}"#)?,
            serde_json::from_str::<DepthRange>(r#"{"min_meters": 5.0, "max_meters": 1.0}"#)
                .map_err(|err| err.to_string()),
        );

        assert_matches!(
            parsed,
            (range, Err(message))
                if range == DepthRange { min_meters: 0.5, max_meters: 8.0 }
                    && message.starts_with("depth range [5, 1] must be finite with 0 < min < max")
        );
        Ok(())
    }

    #[rstest]
    #[case::zero_min(0.0, 5.0)]
    #[case::negative_min(-1.0, 5.0)]
    #[case::inverted(5.0, 2.0)]
    #[case::equal(2.0, 2.0)]
    #[case::nan(f32::NAN, 2.0)]
    #[case::inf(1.0, f32::INFINITY)]
    fn depth_range_rejects_invalid_bounds(#[case] min_m: f32, #[case] max_m: f32) {
        assert_matches!(
            DepthRange::new(min_m, max_m),
            Err(DepthError::InvalidRange { .. })
        );
    }

    #[test]
    fn depth_map_validates_length_and_focal_length() -> Result<(), Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 2)?;
        assert_matches!(
            DepthMap::new(dims, vec![1.0; 3], 500.0),
            Err(DepthError::LengthMismatch {
                actual: 3,
                expected: 4
            })
        );
        assert_matches!(
            DepthMap::new(dims, vec![1.0; 4], 0.0),
            Err(DepthError::InvalidFocalLength { .. })
        );
        Ok(())
    }

    #[test]
    fn flat_depth_map_normalises_finite_pixels_to_midpoint()
    -> Result<(), Box<dyn std::error::Error>> {
        let dims = Dimensions::new(2, 1)?;
        let depth = DepthMap::new(dims, vec![2.0, f32::INFINITY], 500.0)?;
        assert_eq!(depth.normalised_inverse_depth(None), vec![0.5, 0.0]);
        Ok(())
    }
}
