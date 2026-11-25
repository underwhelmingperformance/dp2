// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{collections::BTreeMap, str::FromStr};

use crate::{
    DepthMap, Dimensions, EffectConfig, EffectDescriptor, EffectError, ParameterSpec, VideoFrame,
};

/// Extracts validated RGB8 bytes and matching depth map for an effect.
pub(crate) fn require_depth<'a>(
    input: &VideoFrame,
    depth: Option<&'a DepthMap>,
) -> Result<(Vec<u8>, &'a DepthMap), EffectError> {
    let depth = depth.ok_or(EffectError::MissingDepthMap)?;
    if depth.dimensions() != input.dimensions() {
        return Err(EffectError::DimensionMismatch {
            frame_width: input.dimensions().width(),
            frame_height: input.dimensions().height(),
            depth_width: depth.dimensions().width(),
            depth_height: depth.dimensions().height(),
        });
    }
    Ok((input.to_rgb8(), depth))
}

/// Converts packed RGB8 output bytes back into a [`VideoFrame`] matching the
/// input frame's format, dimensions, sequence, and timestamp.
pub(crate) fn output_frame(input: &VideoFrame, rgb: &[u8]) -> Result<VideoFrame, EffectError> {
    VideoFrame::from_rgb8(
        input.dimensions(),
        input.format(),
        input.timestamp_ns(),
        input.sequence(),
        rgb,
    )
    .map_err(EffectError::from)
}

/// The blur radius parameter of the blur effects.
pub(crate) fn blur_strength_spec() -> ParameterSpec {
    ParameterSpec::choice(
        "blur_radius",
        "Blur Strength",
        "10",
        &[("5", "Soft"), ("10", "Medium"), ("16", "Strong")],
    )
}

/// The distance beyond which an effect treats pixels as background.
pub(crate) fn depth_cutoff_spec() -> ParameterSpec {
    ParameterSpec::choice(
        "threshold_meters",
        "Depth Cutoff",
        "auto",
        &[
            ("auto", "Automatic"),
            ("1.5", "1.5 m"),
            ("2.5", "2.5 m"),
            ("4.0", "4 m"),
        ],
    )
}

/// Extracts custom string parameters from an [`EffectConfig`] for the effect
/// that `descriptor` describes, rejecting any key that the descriptor does not
/// list.
pub(crate) fn custom_params<'a>(
    config: &'a EffectConfig,
    descriptor: &EffectDescriptor,
) -> Result<&'a BTreeMap<String, String>, EffectError> {
    let expected_id = descriptor.id.as_str();
    let EffectConfig::Custom { id, parameters } = config else {
        return Err(EffectError::InvalidParameter(format!(
            "expected configuration for effect '{expected_id}'"
        )));
    };
    if id.as_str() != expected_id {
        return Err(EffectError::InvalidParameter(format!(
            "expected configuration for effect '{expected_id}'"
        )));
    }

    let known_keys: Vec<&str> = descriptor
        .parameters
        .iter()
        .map(|parameter| parameter.key.as_str())
        .collect();
    if let Some(unknown) = parameters
        .keys()
        .find(|key| !known_keys.contains(&key.as_str()))
    {
        return Err(EffectError::InvalidParameter(format!(
            "unknown parameter '{unknown}' for effect '{expected_id}' (expected one of: {})",
            known_keys.join(", ")
        )));
    }

    Ok(parameters)
}

/// Parses the parameter `key` with [`FromStr`], or returns the type's default
/// when the key is absent.
pub(crate) fn parse_param<T>(params: &BTreeMap<String, String>, key: &str) -> Result<T, EffectError>
where
    T: FromStr<Err = EffectError> + Default,
{
    params
        .get(key)
        .map_or_else(|| Ok(T::default()), |raw| raw.parse())
}

/// Parses an optional positive finite floating-point parameter, treating
/// `"auto"` or an absent key as `None`.
pub(crate) fn parse_optional_positive_f32(
    params: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<f32>, EffectError> {
    let Some(raw) = params.get(key) else {
        return Ok(None);
    };
    if raw.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let parsed: f32 = raw.parse().map_err(|_| {
        EffectError::InvalidParameter(format!("invalid floating-point value '{raw}' for '{key}'"))
    })?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(EffectError::InvalidParameter(format!(
            "parameter '{key}' must be finite and positive, got {parsed}"
        )));
    }
    Ok(Some(parsed))
}

/// Parses a `#RRGGBB` or `RRGGBB` hexadecimal colour string into RGB bytes.
///
/// # Errors
///
/// Returns [`EffectError::InvalidParameter`] if `hex` is not a six-digit
/// hexadecimal RGB colour.
///
/// # Examples
///
/// ```
/// use dp2_core::parse_hex_rgb;
///
/// assert_eq!(parse_hex_rgb("#1b3a57")?, [0x1b, 0x3a, 0x57]);
/// assert_eq!(parse_hex_rgb("00b140")?, [0x00, 0xb1, 0x40]);
/// # Ok::<(), dp2_core::EffectError>(())
/// ```
pub fn parse_hex_rgb(hex: &str) -> Result<[u8; 3], EffectError> {
    let stripped = hex.strip_prefix('#').unwrap_or(hex);
    if stripped.len() != 6 || !stripped.is_ascii() {
        return Err(EffectError::InvalidParameter(format!(
            "expected #RRGGBB hex colour, got '{hex}'"
        )));
    }
    let parse_byte = |slice: &str| {
        u8::from_str_radix(slice, 16).map_err(|_| {
            EffectError::InvalidParameter(format!("invalid hex colour component in '{hex}'"))
        })
    };
    Ok([
        parse_byte(&stripped[0..2])?,
        parse_byte(&stripped[2..4])?,
        parse_byte(&stripped[4..6])?,
    ])
}

/// Estimates the foreground subject depth and scene background depth in
/// metres.
///
/// Returns `(subject_metres, background_metres)` by sampling the central
/// region for the subject (35th percentile) and the full frame for the
/// background (80th percentile).
///
/// # Examples
///
/// ```
/// use dp2_core::{DepthMap, Dimensions, auto_subject_depth_meters};
///
/// let dims = Dimensions::new(4, 4)?;
/// let depth = DepthMap::new(dims, vec![2.0; 16], 500.0)?;
/// let (subject, background) = auto_subject_depth_meters(&depth);
/// assert!((subject - 2.0).abs() < 1e-6);
/// assert!((background - 2.0).abs() < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub fn auto_subject_depth_meters(depth: &DepthMap) -> (f32, f32) {
    let w = depth.dimensions().width() as usize;
    let h = depth.dimensions().height() as usize;
    let values = depth.values_meters();

    let x0 = w / 4;
    let x1 = (w * 3 / 4).max(x0 + 1).min(w);
    let y0 = h / 4;
    let y1 = (h * 3 / 4).max(y0 + 1).min(h);

    let mut centre_samples = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        let row = &values[y * w..(y + 1) * w];
        for &z in &row[x0..x1] {
            if z.is_finite() && z > 0.0 {
                centre_samples.push(z);
            }
        }
    }

    let mut all_samples = Vec::with_capacity(values.len());
    for &z in values {
        if z.is_finite() && z > 0.0 {
            all_samples.push(z);
        }
    }

    if all_samples.is_empty() {
        return (1.5, 3.0);
    }

    let background = select_percentile(&mut all_samples, 0.80);

    if centre_samples.is_empty() {
        let subject = select_percentile(&mut all_samples, 0.30);
        return (subject, background.max(subject));
    }

    let subject = select_percentile(&mut centre_samples, 0.35);
    (subject, background.max(subject))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "fraction is in [0.0, 1.0] and index is clamped to the slice bounds"
)]
fn select_percentile(samples: &mut [f32], fraction: f32) -> f32 {
    let max_idx = samples.len().saturating_sub(1);
    let idx = ((max_idx as f32) * fraction.clamp(0.0, 1.0)).round() as usize;
    *samples
        .select_nth_unstable_by(idx.min(max_idx), f32::total_cmp)
        .1
}

/// Computes `(cutoff_metres, feather_metres)` for foreground and background
/// separation, resolving `None` automatically from the depth map.
pub(crate) fn resolve_cutoff_and_feather(
    depth: &DepthMap,
    threshold_meters: Option<f32>,
) -> (f32, f32) {
    if let Some(manual) = threshold_meters {
        let feather = (manual * 0.14).clamp(0.05, 0.45);
        return (manual, feather);
    }

    let (subject_m, bg_m) = auto_subject_depth_meters(depth);
    let span = (bg_m - subject_m).max(subject_m * 0.25).max(0.05);

    let cutoff = subject_m + span * 0.40;
    let feather = (span * 0.28).max(0.03);
    (cutoff, feather)
}

/// Evaluates a smooth S-curve transition from `0.0` at `edge0` to `1.0` at
/// `edge1`.
#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if !x.is_finite() {
        return 1.0;
    }
    let width = (edge1 - edge0).max(1e-5);
    let t = ((x - edge0) / width).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Linearly blends two RGB8 triplets with factor `alpha` in `[0.0, 1.0]`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "blended RGB channels are clamped to [0.0, 255.0]"
)]
pub(crate) fn lerp_rgb(a: [u8; 3], b: [u8; 3], alpha: f32) -> [u8; 3] {
    let t = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    [
        (f32::from(a[0]) * inv + f32::from(b[0]) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (f32::from(a[1]) * inv + f32::from(b[1]) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (f32::from(a[2]) * inv + f32::from(b[2]) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

/// Applies a fast, separable two-pass box blur to a packed RGB8 image.
///
/// Running two separable passes approximates a smooth Gaussian kernel in
/// `O(width * height)` time independent of `radius`.
///
/// # Examples
///
/// ```
/// use dp2_core::{Dimensions, box_blur_rgb8};
///
/// let dims = Dimensions::new(4, 4)?;
/// let solid = vec![120_u8; 4 * 4 * 3];
/// let blurred = box_blur_rgb8(&solid, dims, 2);
/// assert_eq!(blurred, solid);
/// # Ok::<(), dp2_core::FrameError>(())
/// ```
#[must_use]
pub fn box_blur_rgb8(rgb: &[u8], dimensions: Dimensions, radius: usize) -> Vec<u8> {
    let w = dimensions.width() as usize;
    let h = dimensions.height() as usize;
    if radius == 0 || w == 0 || h == 0 || rgb.len() < w * h * 3 {
        return rgb.to_vec();
    }

    let mut current = rgb.to_vec();
    let mut temp = vec![0_u8; w * h * 3];

    for _ in 0..2 {
        blur_horizontal(&current, &mut temp, w, h, radius);
        blur_vertical(&temp, &mut current, w, h, radius);
    }

    current
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "averaged RGB channel sum divided by window length fits in u8"
)]
fn blur_horizontal(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    let window = 2 * radius + 1;
    let half = window / 2;
    let max_x = w - 1;

    for y in 0..h {
        let row_offset = y * w * 3;
        let mut sum = [0_usize; 3];

        for dx in 0..window {
            let sx = dx.saturating_sub(radius).min(max_x);
            let idx = row_offset + sx * 3;
            sum[0] += usize::from(src[idx]);
            sum[1] += usize::from(src[idx + 1]);
            sum[2] += usize::from(src[idx + 2]);
        }

        for x in 0..w {
            let out_idx = row_offset + x * 3;
            dst[out_idx] = ((sum[0] + half) / window) as u8;
            dst[out_idx + 1] = ((sum[1] + half) / window) as u8;
            dst[out_idx + 2] = ((sum[2] + half) / window) as u8;

            let old_x = x.saturating_sub(radius);
            let new_x = (x + radius + 1).min(max_x);
            let old_idx = row_offset + old_x * 3;
            let new_idx = row_offset + new_x * 3;
            sum[0] = sum[0] + usize::from(src[new_idx]) - usize::from(src[old_idx]);
            sum[1] = sum[1] + usize::from(src[new_idx + 1]) - usize::from(src[old_idx + 1]);
            sum[2] = sum[2] + usize::from(src[new_idx + 2]) - usize::from(src[old_idx + 2]);
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "averaged RGB channel sum divided by window length fits in u8"
)]
fn blur_vertical(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    let window = 2 * radius + 1;
    let half = window / 2;
    let max_y = h - 1;
    let row_stride = w * 3;

    for x in 0..w {
        let col_offset = x * 3;
        let mut sum = [0_usize; 3];

        for dy in 0..window {
            let sy = dy.saturating_sub(radius).min(max_y);
            let idx = sy * row_stride + col_offset;
            sum[0] += usize::from(src[idx]);
            sum[1] += usize::from(src[idx + 1]);
            sum[2] += usize::from(src[idx + 2]);
        }

        for y in 0..h {
            let out_idx = y * row_stride + col_offset;
            dst[out_idx] = ((sum[0] + half) / window) as u8;
            dst[out_idx + 1] = ((sum[1] + half) / window) as u8;
            dst[out_idx + 2] = ((sum[2] + half) / window) as u8;

            let old_y = y.saturating_sub(radius);
            let new_y = (y + radius + 1).min(max_y);
            let old_idx = old_y * row_stride + col_offset;
            let new_idx = new_y * row_stride + col_offset;
            sum[0] = sum[0] + usize::from(src[new_idx]) - usize::from(src[old_idx]);
            sum[1] = sum[1] + usize::from(src[new_idx + 1]) - usize::from(src[old_idx + 1]);
            sum[2] = sum[2] + usize::from(src[new_idx + 2]) - usize::from(src[old_idx + 2]);
        }
    }
}
