// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::str::FromStr;

use super::helpers::{
    auto_subject_depth_meters, blur_strength_spec, box_blur_rgb8, custom_params, depth_cutoff_spec,
    lerp_rgb, output_frame, parse_hex_rgb, parse_optional_positive_f32, parse_param, require_depth,
    resolve_cutoff_and_feather, smoothstep,
};
use crate::{
    DepthMap, EffectConfig, EffectDescriptor, EffectError, EffectFactory, EffectGroup, EffectId,
    FrameEffect, ParameterSpec, VideoFrame,
};

fn parse_blur_radius(
    params: &std::collections::BTreeMap<String, String>,
    default_radius: usize,
) -> Result<usize, EffectError> {
    let Some(raw) = params.get("blur_radius") else {
        return Ok(default_radius);
    };
    let radius: usize = raw.parse().map_err(|_| {
        EffectError::InvalidParameter(format!("invalid blur_radius '{raw}': expected 1..=64"))
    })?;
    if radius == 0 || radius > 64 {
        return Err(EffectError::InvalidParameter(format!(
            "blur_radius must be between 1 and 64, got {radius}"
        )));
    }
    Ok(radius)
}

/// Configuration for [`DepthOfFieldEffect`].
#[derive(Debug, Clone, PartialEq)]
pub struct DepthOfFieldConfig {
    /// Maximum blur radius in pixels for out-of-focus regions (`1..=64`).
    pub blur_radius: usize,
    /// Optional focus distance in metres. `None` tracks the central subject.
    pub focus_meters: Option<f32>,
}

impl Default for DepthOfFieldConfig {
    fn default() -> Self {
        Self {
            blur_radius: 10,
            focus_meters: None,
        }
    }
}

/// Simulates optical depth-of-field bokeh using the metric depth map.
///
/// Pixels near the focus plane stay sharp while regions in front of or behind
/// the focus plane blend smoothly into progressively stronger blur.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthOfFieldEffect {
    blur_radius: usize,
    focus_meters: Option<f32>,
}

impl DepthOfFieldEffect {
    /// Registered identifier for the depth-of-field effect.
    pub const ID: &'static str = "depth-of-field";

    /// Constructs a validated depth-of-field effect.
    ///
    /// # Errors
    ///
    /// Returns [`EffectError::InvalidParameter`] if `blur_radius` is outside
    /// `1..=64` or `focus_meters` is non-positive or non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthOfFieldConfig, DepthOfFieldEffect};
    ///
    /// let effect = DepthOfFieldEffect::new(&DepthOfFieldConfig::default())?;
    /// assert_eq!(effect.blur_radius(), 10);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn new(config: &DepthOfFieldConfig) -> Result<Self, EffectError> {
        if config.blur_radius == 0 || config.blur_radius > 64 {
            return Err(EffectError::InvalidParameter(format!(
                "blur_radius must be between 1 and 64, got {}",
                config.blur_radius
            )));
        }
        if let Some(focus) = config.focus_meters
            && (!focus.is_finite() || focus <= 0.0)
        {
            return Err(EffectError::InvalidParameter(format!(
                "focus_meters must be finite and positive, got {focus}"
            )));
        }
        Ok(Self {
            blur_radius: config.blur_radius,
            focus_meters: config.focus_meters,
        })
    }

    /// Returns the configured maximum blur radius in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthOfFieldConfig, DepthOfFieldEffect};
    ///
    /// let effect = DepthOfFieldEffect::new(&DepthOfFieldConfig {
    ///     blur_radius: 14,
    ///     focus_meters: Some(1.5),
    /// })?;
    /// assert_eq!(effect.blur_radius(), 14);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub const fn blur_radius(&self) -> usize {
        self.blur_radius
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthOfFieldEffect;
    ///
    /// assert_eq!(
    ///     DepthOfFieldEffect::static_descriptor().id.as_str(),
    ///     "depth-of-field"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Portrait Bokeh".into(),
            description: "Optical depth-of-field blur scaled by distance from the focus plane"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::Background),
            parameters: vec![
                ParameterSpec::choice(
                    "focus_meters",
                    "Focus Distance",
                    "auto",
                    &[
                        ("auto", "Automatic"),
                        ("1.0", "Near"),
                        ("2.5", "Middle"),
                        ("5.0", "Far"),
                    ],
                ),
                blur_strength_spec(),
            ],
        }
    }
}

impl FrameEffect for DepthOfFieldEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let dims = input.dimensions();
        let soft_radius = (self.blur_radius / 2).max(1);
        let soft = box_blur_rgb8(&sharp, dims, soft_radius);
        let strong = box_blur_rgb8(&sharp, dims, self.blur_radius);

        let (subject_m, bg_m) = auto_subject_depth_meters(depth);
        let focus_m = self.focus_meters.unwrap_or(subject_m).max(0.05);
        let inv_focus = 1.0 / focus_m;
        let inv_bg = 1.0 / bg_m.max(focus_m * 1.35);
        let inv_span = (inv_focus - inv_bg).abs().max(0.15);

        let mut out = vec![0_u8; sharp.len()];
        for (idx, &z) in depth.values_meters().iter().enumerate() {
            let coc = if z.is_finite() && z > 0.0 {
                let delta = (1.0 / z - inv_focus).abs();
                smoothstep(inv_span * 0.14, inv_span * 0.95, delta)
            } else {
                1.0
            };

            let offset = idx * 3;
            let p_sharp = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
            let p_soft = [soft[offset], soft[offset + 1], soft[offset + 2]];
            let p_strong = [strong[offset], strong[offset + 1], strong[offset + 2]];

            let rgb = if coc <= 0.5 {
                lerp_rgb(p_sharp, p_soft, coc * 2.0)
            } else {
                lerp_rgb(p_soft, p_strong, (coc - 0.5) * 2.0)
            };
            out[offset..offset + 3].copy_from_slice(&rgb);
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`DepthOfFieldEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DepthOfFieldEffectFactory;

impl EffectFactory for DepthOfFieldEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        DepthOfFieldEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &DepthOfFieldEffect::static_descriptor())?;
        let blur_radius = parse_blur_radius(params, DepthOfFieldConfig::default().blur_radius)?;
        let focus_meters = parse_optional_positive_f32(params, "focus_meters")?;
        let effect = DepthOfFieldEffect::new(&DepthOfFieldConfig {
            blur_radius,
            focus_meters,
        })?;
        Ok(Box::new(effect))
    }
}

/// Configuration for [`BackgroundBlurEffect`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundBlurConfig {
    /// Blur radius in pixels for background regions (`1..=64`).
    pub blur_radius: usize,
    /// Optional cutoff distance in metres. `None` adapts to the scene.
    pub threshold_meters: Option<f32>,
}

impl Default for BackgroundBlurConfig {
    fn default() -> Self {
        Self {
            blur_radius: 10,
            threshold_meters: None,
        }
    }
}

/// Blurs everything behind a metric depth threshold while keeping the
/// foreground subject sharp.
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundBlurEffect {
    blur_radius: usize,
    threshold_meters: Option<f32>,
}

impl BackgroundBlurEffect {
    /// Registered identifier for the background-blur effect.
    pub const ID: &'static str = "background-blur";

    /// Constructs a validated background-blur effect.
    ///
    /// # Errors
    ///
    /// Returns [`EffectError::InvalidParameter`] if `blur_radius` is outside
    /// `1..=64` or `threshold_meters` is non-positive or non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{BackgroundBlurConfig, BackgroundBlurEffect};
    ///
    /// let effect = BackgroundBlurEffect::new(&BackgroundBlurConfig::default())?;
    /// assert_eq!(effect.blur_radius(), 10);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn new(config: &BackgroundBlurConfig) -> Result<Self, EffectError> {
        if config.blur_radius == 0 || config.blur_radius > 64 {
            return Err(EffectError::InvalidParameter(format!(
                "blur_radius must be between 1 and 64, got {}",
                config.blur_radius
            )));
        }
        if let Some(threshold) = config.threshold_meters
            && (!threshold.is_finite() || threshold <= 0.0)
        {
            return Err(EffectError::InvalidParameter(format!(
                "threshold_meters must be finite and positive, got {threshold}"
            )));
        }
        Ok(Self {
            blur_radius: config.blur_radius,
            threshold_meters: config.threshold_meters,
        })
    }

    /// Returns the configured background blur radius in pixels.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{BackgroundBlurConfig, BackgroundBlurEffect};
    ///
    /// let effect = BackgroundBlurEffect::new(&BackgroundBlurConfig {
    ///     blur_radius: 12,
    ///     threshold_meters: Some(2.0),
    /// })?;
    /// assert_eq!(effect.blur_radius(), 12);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub const fn blur_radius(&self) -> usize {
        self.blur_radius
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::BackgroundBlurEffect;
    ///
    /// assert_eq!(
    ///     BackgroundBlurEffect::static_descriptor().id.as_str(),
    ///     "background-blur"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Background Blur".into(),
            description: "Keeps the foreground subject sharp and softly blurs the background"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::Background),
            parameters: vec![blur_strength_spec(), depth_cutoff_spec()],
        }
    }
}

impl FrameEffect for BackgroundBlurEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let dims = input.dimensions();
        let blurred = box_blur_rgb8(&sharp, dims, self.blur_radius);
        let (cutoff, feather) = resolve_cutoff_and_feather(depth, self.threshold_meters);

        let mut out = vec![0_u8; sharp.len()];
        for (idx, &z) in depth.values_meters().iter().enumerate() {
            let alpha = smoothstep(cutoff - feather, cutoff + feather, z);
            let offset = idx * 3;
            let fg = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
            let bg = [blurred[offset], blurred[offset + 1], blurred[offset + 2]];
            let rgb = lerp_rgb(fg, bg, alpha);
            out[offset..offset + 3].copy_from_slice(&rgb);
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`BackgroundBlurEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub struct BackgroundBlurEffectFactory;

impl EffectFactory for BackgroundBlurEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        BackgroundBlurEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &BackgroundBlurEffect::static_descriptor())?;
        let blur_radius = parse_blur_radius(params, BackgroundBlurConfig::default().blur_radius)?;
        let threshold_meters = parse_optional_positive_f32(params, "threshold_meters")?;
        let effect = BackgroundBlurEffect::new(&BackgroundBlurConfig {
            blur_radius,
            threshold_meters,
        })?;
        Ok(Box::new(effect))
    }
}

/// Backdrop style used by [`BackgroundReplaceEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackdropStyle {
    /// Warm sunset studio gradient from deep indigo to amber.
    #[default]
    Gradient,
    /// Solid RGB colour (for example studio slate or chroma-key green).
    Solid([u8; 3]),
}

/// Parses a backdrop string (`"gradient"` or `"#RRGGBB"`).
///
/// # Errors
///
/// Returns [`EffectError::InvalidParameter`] if the value is neither
/// `"gradient"` nor a valid hexadecimal colour.
///
/// # Examples
///
/// ```
/// use dp2_core::BackdropStyle;
///
/// assert_eq!(
///     "gradient".parse::<BackdropStyle>()?,
///     BackdropStyle::Gradient
/// );
/// assert_eq!(
///     "#00b140".parse::<BackdropStyle>()?,
///     BackdropStyle::Solid([0, 177, 64])
/// );
/// # Ok::<(), dp2_core::EffectError>(())
/// ```
impl FromStr for BackdropStyle {
    type Err = EffectError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw.eq_ignore_ascii_case("gradient") {
            return Ok(Self::Gradient);
        }
        Ok(Self::Solid(parse_hex_rgb(raw)?))
    }
}

impl BackdropStyle {
    fn sample(self, x_frac: f32, y_frac: f32) -> [u8; 3] {
        match self {
            Self::Solid(rgb) => rgb,
            Self::Gradient => {
                let top = [24_u8, 34, 68];
                let mid = [98_u8, 46, 102];
                let bottom = [219_u8, 128, 72];
                let blend = (y_frac * 0.85 + x_frac * 0.15).clamp(0.0, 1.0);
                if blend < 0.55 {
                    lerp_rgb(top, mid, blend / 0.55)
                } else {
                    lerp_rgb(mid, bottom, (blend - 0.55) / 0.45)
                }
            }
        }
    }
}

/// Configuration for [`BackgroundReplaceEffect`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundReplaceConfig {
    /// Backdrop drawn behind the depth cutoff.
    pub backdrop: BackdropStyle,
    /// Optional cutoff distance in metres. `None` adapts to the scene.
    pub threshold_meters: Option<f32>,
}

impl Default for BackgroundReplaceConfig {
    fn default() -> Self {
        Self {
            backdrop: BackdropStyle::Gradient,
            threshold_meters: None,
        }
    }
}

/// Replaces pixels beyond a depth threshold with a gradient or solid backdrop.
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundReplaceEffect {
    backdrop: BackdropStyle,
    threshold_meters: Option<f32>,
}

impl BackgroundReplaceEffect {
    /// Registered identifier for the background-replacement effect.
    pub const ID: &'static str = "background-replace";

    /// Constructs a validated background-replacement effect.
    ///
    /// # Errors
    ///
    /// Returns [`EffectError::InvalidParameter`] if `threshold_meters` is
    /// non-positive or non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{BackdropStyle, BackgroundReplaceConfig, BackgroundReplaceEffect};
    ///
    /// let effect = BackgroundReplaceEffect::new(&BackgroundReplaceConfig::default())?;
    /// assert_eq!(effect.backdrop(), BackdropStyle::Gradient);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn new(config: &BackgroundReplaceConfig) -> Result<Self, EffectError> {
        if let Some(threshold) = config.threshold_meters
            && (!threshold.is_finite() || threshold <= 0.0)
        {
            return Err(EffectError::InvalidParameter(format!(
                "threshold_meters must be finite and positive, got {threshold}"
            )));
        }
        Ok(Self {
            backdrop: config.backdrop,
            threshold_meters: config.threshold_meters,
        })
    }

    /// Returns the configured backdrop style.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{BackdropStyle, BackgroundReplaceConfig, BackgroundReplaceEffect};
    ///
    /// let effect = BackgroundReplaceEffect::new(&BackgroundReplaceConfig {
    ///     backdrop: BackdropStyle::Solid([0, 177, 64]),
    ///     threshold_meters: None,
    /// })?;
    /// assert_eq!(effect.backdrop(), BackdropStyle::Solid([0, 177, 64]));
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub const fn backdrop(&self) -> BackdropStyle {
        self.backdrop
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::BackgroundReplaceEffect;
    ///
    /// assert_eq!(
    ///     BackgroundReplaceEffect::static_descriptor().id.as_str(),
    ///     "background-replace"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Virtual Background".into(),
            description: "Replaces the background with a gradient, solid colour, or chroma key"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::Background),
            parameters: vec![
                ParameterSpec::choice(
                    "background",
                    "Background",
                    "gradient",
                    &[
                        ("gradient", "Sunset"),
                        ("#1b3a57", "Studio"),
                        ("#1f2428", "Dark"),
                        ("#00b140", "Green Screen"),
                    ],
                ),
                depth_cutoff_spec(),
            ],
        }
    }
}

impl FrameEffect for BackgroundReplaceEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "image dimensions fit comfortably in f32 mantissa"
    )]
    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let dims = input.dimensions();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let max_x = (w.saturating_sub(1)).max(1) as f32;
        let max_y = (h.saturating_sub(1)).max(1) as f32;
        let (cutoff, feather) = resolve_cutoff_and_feather(depth, self.threshold_meters);

        let mut out = vec![0_u8; sharp.len()];
        for (idx, &z) in depth.values_meters().iter().enumerate() {
            let x = (idx % w) as f32 / max_x;
            let y = (idx / w) as f32 / max_y;
            let alpha = smoothstep(cutoff - feather, cutoff + feather, z);
            let offset = idx * 3;
            let fg = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
            let bg = self.backdrop.sample(x, y);
            let rgb = lerp_rgb(fg, bg, alpha);
            out[offset..offset + 3].copy_from_slice(&rgb);
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`BackgroundReplaceEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub struct BackgroundReplaceEffectFactory;

impl EffectFactory for BackgroundReplaceEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        BackgroundReplaceEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &BackgroundReplaceEffect::static_descriptor())?;
        let backdrop = parse_param::<BackdropStyle>(params, "background")?;
        let threshold_meters = parse_optional_positive_f32(params, "threshold_meters")?;
        let effect = BackgroundReplaceEffect::new(&BackgroundReplaceConfig {
            backdrop,
            threshold_meters,
        })?;
        Ok(Box::new(effect))
    }
}
