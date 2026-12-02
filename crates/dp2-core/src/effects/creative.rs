// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::str::FromStr;

use super::helpers::{
    auto_subject_depth_meters, check_optional_meters, custom_params, depth_cutoff_spec, lerp_rgb,
    output_frame, require_depth, resolve_cutoff_and_feather, smoothstep,
};
use crate::{
    BuiltInEffect, Colormap, DepthMap, EffectConfig, EffectDescriptor, EffectError, EffectGroup,
    EffectId, FrameEffect, InvalidValue, ParameterSpec, VideoFrame,
    effect::{EffectFactory, colormap_spec},
};

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "channel value is clamped to [0.0, 255.0]"
)]
fn to_u8(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

/// Background treatment used by [`ColourPopEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColourPopStyle {
    /// High-contrast monochrome background.
    #[default]
    Monochrome,
    /// Warm vintage sepia background.
    Sepia,
    /// Cinematic darkened background.
    Dimmed,
}

/// Parses a colour-pop background style name.
///
/// # Errors
///
/// Returns [`InvalidValue`] for unrecognised names.
///
/// # Examples
///
/// ```
/// use dp2_core::ColourPopStyle;
///
/// assert_eq!("sepia".parse::<ColourPopStyle>()?, ColourPopStyle::Sepia);
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for ColourPopStyle {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "monochrome" | "bw" | "greyscale" | "grayscale" => Ok(Self::Monochrome),
            "sepia" => Ok(Self::Sepia),
            "dimmed" | "dim" => Ok(Self::Dimmed),
            _ => Err(InvalidValue::new(raw, "monochrome, sepia or dimmed")),
        }
    }
}

impl ColourPopStyle {
    fn transform(self, rgb: [u8; 3]) -> [u8; 3] {
        let r = f32::from(rgb[0]);
        let g = f32::from(rgb[1]);
        let b = f32::from(rgb[2]);
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        match self {
            Self::Monochrome => {
                let contrast = ((luma - 128.0) * 1.15 + 128.0).clamp(0.0, 255.0);
                let v = to_u8(contrast);
                [v, v, v]
            }
            Self::Sepia => [
                to_u8((luma * 1.08 + 18.0).min(255.0)),
                to_u8((luma * 0.90 + 8.0).min(255.0)),
                to_u8(luma * 0.68),
            ],
            Self::Dimmed => [
                to_u8(r * 0.28 + luma * 0.10),
                to_u8(g * 0.28 + luma * 0.10),
                to_u8(b * 0.32 + luma * 0.12),
            ],
        }
    }
}

/// Configuration for [`ColourPopEffect`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColourPopConfig {
    /// Background treatment behind the depth threshold.
    pub style: ColourPopStyle,
    /// Optional cutoff distance in metres. `None` adapts to the scene.
    pub threshold_meters: Option<f32>,
}

impl Default for ColourPopConfig {
    fn default() -> Self {
        Self {
            style: ColourPopStyle::Monochrome,
            threshold_meters: None,
        }
    }
}

/// Keeps the foreground subject in vivid colour while desaturating or dimming
/// the background.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourPopEffect {
    style: ColourPopStyle,
    threshold_meters: Option<f32>,
}

impl ColourPopEffect {
    /// Registered identifier for the colour-pop effect.
    pub const ID: &'static str = "colour-pop";

    /// Constructs a validated colour-pop effect.
    ///
    /// # Errors
    ///
    /// Returns [`EffectError::InvalidParameter`] if `threshold_meters` is
    /// non-positive or non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ColourPopConfig, ColourPopEffect, ColourPopStyle};
    ///
    /// let effect = ColourPopEffect::new(&ColourPopConfig::default())?;
    /// assert_eq!(effect.style(), ColourPopStyle::Monochrome);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    pub fn new(config: &ColourPopConfig) -> Result<Self, EffectError> {
        check_optional_meters(Self::ID, "threshold_meters", config.threshold_meters)?;
        Ok(Self {
            style: config.style,
            threshold_meters: config.threshold_meters,
        })
    }

    /// Returns the configured background treatment.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ColourPopConfig, ColourPopEffect, ColourPopStyle};
    ///
    /// let effect = ColourPopEffect::new(&ColourPopConfig {
    ///     style: ColourPopStyle::Dimmed,
    ///     threshold_meters: None,
    /// })?;
    /// assert_eq!(effect.style(), ColourPopStyle::Dimmed);
    /// # Ok::<(), dp2_core::EffectError>(())
    /// ```
    #[must_use]
    pub const fn style(&self) -> ColourPopStyle {
        self.style
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ColourPopEffect;
    ///
    /// assert_eq!(
    ///     ColourPopEffect::static_descriptor().id.as_str(),
    ///     "colour-pop"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Color Pop".into(),
            description: "Keeps the subject in color while turning the background monochrome"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::Background),
            parameters: vec![
                ParameterSpec::choice(
                    "style",
                    "Background Style",
                    "monochrome",
                    &[
                        ("monochrome", "Monochrome"),
                        ("sepia", "Sepia"),
                        ("dimmed", "Dimmed"),
                    ],
                ),
                depth_cutoff_spec(),
            ],
        }
    }
}

impl FrameEffect for ColourPopEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        Some(BuiltInEffect::ColourPop(ColourPopConfig {
            style: self.style,
            threshold_meters: self.threshold_meters,
        }))
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let depth = &depth;
        let (cutoff, feather) = resolve_cutoff_and_feather(depth, self.threshold_meters);

        let mut out = vec![0_u8; sharp.len()];
        for (idx, &z) in depth.values_meters().iter().enumerate() {
            let alpha = smoothstep(cutoff - feather, cutoff + feather, z);
            let offset = idx * 3;
            let fg = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
            let bg = self.style.transform(fg);
            let rgb = lerp_rgb(fg, bg, alpha);
            out[offset..offset + 3].copy_from_slice(&rgb);
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`ColourPopEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ColourPopEffectFactory;

impl EffectFactory for ColourPopEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        ColourPopEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &ColourPopEffect::static_descriptor())?;
        let style = params.parse::<ColourPopStyle>("style")?;
        let threshold_meters = params.optional_meters("threshold_meters")?;
        Ok(Box::new(ColourPopEffect::new(&ColourPopConfig {
            style,
            threshold_meters,
        })?))
    }
}

/// Fog thickness preset for [`DepthFogEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FogDensity {
    /// Subtle distant haze.
    Light,
    /// Balanced atmospheric mist.
    #[default]
    Medium,
    /// Dense fog starting just behind the subject.
    Heavy,
}

/// Parses a fog density preset (`light`, `medium`, or `heavy`).
///
/// # Errors
///
/// Returns [`InvalidValue`] for unknown values.
///
/// # Examples
///
/// ```
/// use dp2_core::FogDensity;
///
/// assert_eq!("heavy".parse::<FogDensity>()?, FogDensity::Heavy);
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for FogDensity {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "light" => Ok(Self::Light),
            "medium" => Ok(Self::Medium),
            "heavy" => Ok(Self::Heavy),
            _ => Err(InvalidValue::new(raw, "light, medium or heavy")),
        }
    }
}

impl FogDensity {
    /// The fog's extinction coefficient: how quickly the fog thickens with
    /// distance beyond the subject.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FogDensity;
    ///
    /// assert!(FogDensity::Heavy.strength() > FogDensity::Light.strength());
    /// ```
    #[must_use]
    pub const fn strength(self) -> f32 {
        match self {
            Self::Light => 1.2,
            Self::Medium => 2.4,
            Self::Heavy => 4.2,
        }
    }
}

/// Colour tint for [`DepthFogEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FogTint {
    /// Cool coastal blue-grey mist.
    #[default]
    Mist,
    /// Warm golden-hour atmospheric haze.
    Golden,
    /// Moody cyan-violet twilight fog.
    Cyber,
}

/// Parses a fog tint preset (`mist`, `golden`, or `cyber`).
///
/// # Errors
///
/// Returns [`InvalidValue`] for unknown values.
///
/// # Examples
///
/// ```
/// use dp2_core::FogTint;
///
/// assert_eq!("golden".parse::<FogTint>()?, FogTint::Golden);
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for FogTint {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "mist" => Ok(Self::Mist),
            "golden" => Ok(Self::Golden),
            "cyber" => Ok(Self::Cyber),
            _ => Err(InvalidValue::new(raw, "mist, golden or cyber")),
        }
    }
}

impl FogTint {
    /// The fog's colour as RGB bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FogTint;
    ///
    /// assert_eq!(FogTint::Mist.rgb(), [206, 218, 232]);
    /// ```
    #[must_use]
    pub const fn rgb(self) -> [u8; 3] {
        match self {
            Self::Mist => [206, 218, 232],
            Self::Golden => [246, 198, 134],
            Self::Cyber => [52, 24, 96],
        }
    }
}

/// Configuration for [`DepthFogEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DepthFogConfig {
    /// Fog thickness preset.
    pub density: FogDensity,
    /// Fog colour tint.
    pub tint: FogTint,
}

/// Applies Beer-Lambert exponential atmospheric fog driven by metric depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthFogEffect {
    density: FogDensity,
    tint: FogTint,
}

impl DepthFogEffect {
    /// Registered identifier for the atmospheric-fog effect.
    pub const ID: &'static str = "depth-fog";

    /// Constructs an atmospheric-fog effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthFogConfig, DepthFogEffect, FogTint};
    ///
    /// let effect = DepthFogEffect::new(DepthFogConfig::default());
    /// assert_eq!(effect.tint(), FogTint::Mist);
    /// ```
    #[must_use]
    pub const fn new(config: DepthFogConfig) -> Self {
        Self {
            density: config.density,
            tint: config.tint,
        }
    }

    /// Returns the configured fog tint.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthFogConfig, DepthFogEffect, FogDensity, FogTint};
    ///
    /// let effect = DepthFogEffect::new(DepthFogConfig {
    ///     density: FogDensity::Heavy,
    ///     tint: FogTint::Cyber,
    /// });
    /// assert_eq!(effect.tint(), FogTint::Cyber);
    /// ```
    #[must_use]
    pub const fn tint(&self) -> FogTint {
        self.tint
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthFogEffect;
    ///
    /// assert_eq!(DepthFogEffect::static_descriptor().id.as_str(), "depth-fog");
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Atmospheric Fog".into(),
            description: "Adds physically motivated exponential haze based on scene distance"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::Scene),
            parameters: vec![
                ParameterSpec::choice(
                    "tint",
                    "Fog Color",
                    "mist",
                    &[
                        ("mist", "Mist"),
                        ("golden", "Golden Hour"),
                        ("cyber", "Cyber"),
                    ],
                ),
                ParameterSpec::choice(
                    "density",
                    "Density",
                    "medium",
                    &[("light", "Light"), ("medium", "Medium"), ("heavy", "Heavy")],
                ),
            ],
        }
    }
}

impl FrameEffect for DepthFogEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        Some(BuiltInEffect::DepthFog(DepthFogConfig {
            density: self.density,
            tint: self.tint,
        }))
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let depth = &depth;
        let (subject_m, bg_m) = auto_subject_depth_meters(depth);
        let span = (bg_m - subject_m).max(subject_m * 0.35).max(0.1);
        let fog_rgb = self.tint.rgb();
        let strength = self.density.strength();

        let mut out = vec![0_u8; sharp.len()];
        for (idx, &z) in depth.values_meters().iter().enumerate() {
            let fog_factor = if z.is_finite() && z > 0.0 {
                let relative = ((z - subject_m * 1.05) / span).max(0.0);
                1.0 - (-strength * relative).exp()
            } else {
                0.95
            };
            let offset = idx * 3;
            let pixel = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
            let rgb = lerp_rgb(pixel, fog_rgb, fog_factor.clamp(0.0, 0.96));
            out[offset..offset + 3].copy_from_slice(&rgb);
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`DepthFogEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct DepthFogEffectFactory;

impl EffectFactory for DepthFogEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        DepthFogEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &DepthFogEffect::static_descriptor())?;
        let density = params.parse::<FogDensity>("density")?;
        let tint = params.parse::<FogTint>("tint")?;
        Ok(Box::new(DepthFogEffect::new(DepthFogConfig {
            density,
            tint,
        })))
    }
}

/// Visual style for [`DepthContoursEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContourStyle {
    /// Glowing depth contour rings drawn over the live camera feed.
    #[default]
    Overlay,
    /// Dark lidar scanner canvas with bright cyan elevation rings.
    Lidar,
    /// Architectural cyanotype blueprint with crisp white contour lines.
    Blueprint,
}

/// Parses a contour style name (`overlay`, `lidar`, or `blueprint`).
///
/// # Errors
///
/// Returns [`InvalidValue`] for unknown names.
///
/// # Examples
///
/// ```
/// use dp2_core::ContourStyle;
///
/// assert_eq!("lidar".parse::<ContourStyle>()?, ContourStyle::Lidar);
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for ContourStyle {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "overlay" => Ok(Self::Overlay),
            "lidar" => Ok(Self::Lidar),
            "blueprint" => Ok(Self::Blueprint),
            _ => Err(InvalidValue::new(raw, "overlay, lidar or blueprint")),
        }
    }
}

/// Ring frequency for [`DepthContoursEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContourSpacing {
    /// Tightly packed topographic rings.
    Fine,
    /// Balanced contour rings.
    #[default]
    Medium,
    /// Broad contour bands.
    Wide,
}

/// Parses a contour spacing preset (`fine`, `medium`, or `wide`).
///
/// # Errors
///
/// Returns [`InvalidValue`] for unknown names.
///
/// # Examples
///
/// ```
/// use dp2_core::ContourSpacing;
///
/// assert_eq!("fine".parse::<ContourSpacing>()?, ContourSpacing::Fine);
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for ContourSpacing {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "fine" => Ok(Self::Fine),
            "medium" => Ok(Self::Medium),
            "wide" => Ok(Self::Wide),
            _ => Err(InvalidValue::new(raw, "fine, medium or wide")),
        }
    }
}

impl ContourSpacing {
    /// The number of rings between the nearest and farthest depths.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ContourSpacing;
    ///
    /// assert!(ContourSpacing::Fine.bands() > ContourSpacing::Wide.bands());
    /// ```
    #[must_use]
    pub const fn bands(self) -> f32 {
        match self {
            Self::Fine => 22.0,
            Self::Medium => 13.0,
            Self::Wide => 7.0,
        }
    }
}

/// Configuration for [`DepthContoursEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DepthContoursConfig {
    /// Visual rendering style.
    pub style: ContourStyle,
    /// Spacing between elevation rings.
    pub spacing: ContourSpacing,
}

/// Draws topographic iso-depth elevation contours across the scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthContoursEffect {
    style: ContourStyle,
    spacing: ContourSpacing,
}

impl DepthContoursEffect {
    /// Registered identifier for the depth-contours effect.
    pub const ID: &'static str = "depth-contours";

    /// Constructs a depth-contours effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ContourStyle, DepthContoursConfig, DepthContoursEffect};
    ///
    /// let effect = DepthContoursEffect::new(DepthContoursConfig::default());
    /// assert_eq!(effect.style(), ContourStyle::Overlay);
    /// ```
    #[must_use]
    pub const fn new(config: DepthContoursConfig) -> Self {
        Self {
            style: config.style,
            spacing: config.spacing,
        }
    }

    /// Returns the configured visual style.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ContourSpacing, ContourStyle, DepthContoursConfig, DepthContoursEffect};
    ///
    /// let effect = DepthContoursEffect::new(DepthContoursConfig {
    ///     style: ContourStyle::Blueprint,
    ///     spacing: ContourSpacing::Fine,
    /// });
    /// assert_eq!(effect.style(), ContourStyle::Blueprint);
    /// ```
    #[must_use]
    pub const fn style(&self) -> ContourStyle {
        self.style
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthContoursEffect;
    ///
    /// assert_eq!(
    ///     DepthContoursEffect::static_descriptor().id.as_str(),
    ///     "depth-contours"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Lidar Contours".into(),
            description: "Draws topographic iso-depth contour lines across the 3D scene".into(),
            requires_depth: true,
            group: Some(EffectGroup::Scene),
            parameters: vec![
                ParameterSpec::choice(
                    "style",
                    "Style",
                    "overlay",
                    &[
                        ("overlay", "Overlay"),
                        ("lidar", "Lidar Dark"),
                        ("blueprint", "Blueprint"),
                    ],
                ),
                ParameterSpec::choice(
                    "spacing",
                    "Ring Spacing",
                    "medium",
                    &[("fine", "Fine"), ("medium", "Medium"), ("wide", "Wide")],
                ),
            ],
        }
    }
}

impl FrameEffect for DepthContoursEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        Some(BuiltInEffect::DepthContours(DepthContoursConfig {
            style: self.style,
            spacing: self.spacing,
        }))
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let depth = &depth;
        let normalised = depth.normalised_inverse_depth(None);
        let bands = self.spacing.bands();

        let mut out = vec![0_u8; sharp.len()];
        for (idx, &t) in normalised.iter().enumerate() {
            let phase = (t * bands).fract();
            let dist = phase.min(1.0 - phase);
            let line = 1.0 - smoothstep(0.03, 0.11, dist);

            let offset = idx * 3;
            let src = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
            let luma = 0.2126 * f32::from(src[0])
                + 0.7152 * f32::from(src[1])
                + 0.0722 * f32::from(src[2]);

            let rgb = match self.style {
                ContourStyle::Overlay => {
                    let ring = lerp_rgb([0, 210, 255], [255, 196, 64], t);
                    lerp_rgb(src, ring, line * 0.85)
                }
                ContourStyle::Lidar => {
                    let base = [
                        to_u8(8.0 + luma * 0.08),
                        to_u8(16.0 + luma * 0.16),
                        to_u8(22.0 + luma * 0.22),
                    ];
                    let ring = lerp_rgb([16, 170, 220], [110, 255, 210], t);
                    lerp_rgb(base, ring, line)
                }
                ContourStyle::Blueprint => {
                    let base = [
                        to_u8(14.0 + luma * 0.12),
                        to_u8(52.0 + luma * 0.24),
                        to_u8(122.0 + luma * 0.34),
                    ];
                    lerp_rgb(base, [235, 246, 255], line * 0.92)
                }
            };
            out[offset..offset + 3].copy_from_slice(&rgb);
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`DepthContoursEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct DepthContoursEffectFactory;

impl EffectFactory for DepthContoursEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        DepthContoursEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &DepthContoursEffect::static_descriptor())?;
        let style = params.parse::<ContourStyle>("style")?;
        let spacing = params.parse::<ContourSpacing>("spacing")?;
        Ok(Box::new(DepthContoursEffect::new(DepthContoursConfig {
            style,
            spacing,
        })))
    }
}

/// Virtual lighting preset for [`DepthRelightEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RelightPreset {
    /// Clean studio key light from upper-left with soft depth falloff.
    Studio,
    /// Warm golden key light with a crisp rim highlight.
    WarmRim,
    /// Dual-colour cyberpunk magenta and cyan side lighting.
    #[default]
    Neon,
    /// High-contrast monochrome film-noir key lighting.
    Noir,
}

/// Parses a relighting preset (`studio`, `warm-rim`, `neon`, or `noir`).
///
/// # Errors
///
/// Returns [`InvalidValue`] for unknown names.
///
/// # Examples
///
/// ```
/// use dp2_core::RelightPreset;
///
/// assert_eq!("noir".parse::<RelightPreset>()?, RelightPreset::Noir);
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for RelightPreset {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "studio" => Ok(Self::Studio),
            "warm-rim" | "warm" => Ok(Self::WarmRim),
            "neon" => Ok(Self::Neon),
            "noir" => Ok(Self::Noir),
            _ => Err(InvalidValue::new(raw, "studio, warm-rim, neon or noir")),
        }
    }
}

impl RelightPreset {
    fn shade(self, src: [u8; 3], normal: [f32; 3], depth_t: f32) -> [u8; 3] {
        let r = f32::from(src[0]);
        let g = f32::from(src[1]);
        let b = f32::from(src[2]);
        let fg_boost = 0.42 + 0.68 * depth_t;
        let rim = (1.0 - normal[2].clamp(0.0, 1.0)).powf(2.0);

        match self {
            Self::Studio => {
                let key = dot(normal, [-0.55, -0.55, 0.63]).max(0.0);
                let gain = (0.45 + 0.95 * key + 0.25 * rim) * fg_boost;
                [to_u8(r * gain), to_u8(g * gain), to_u8(b * gain * 0.98)]
            }
            Self::WarmRim => {
                let key = dot(normal, [0.60, -0.50, 0.62]).max(0.0);
                let base = (0.38 + 0.80 * key) * fg_boost;
                let glow = rim * 120.0 * (0.4 + 0.6 * depth_t);
                [
                    to_u8(r * base * 1.08 + glow),
                    to_u8(g * base * 0.96 + glow * 0.62),
                    to_u8(b * base * 0.84 + glow * 0.18),
                ]
            }
            Self::Neon => {
                let left = dot(normal, [-0.82, -0.25, 0.52]).max(0.0);
                let right = dot(normal, [0.82, 0.20, 0.54]).max(0.0);
                let base = 0.28 * fg_boost;
                [
                    to_u8(r * base + left * 185.0 + right * 20.0 + rim * 65.0),
                    to_u8(g * base + left * 28.0 + right * 175.0 + rim * 50.0),
                    to_u8(b * base + left * 165.0 + right * 205.0 + rim * 95.0),
                ]
            }
            Self::Noir => {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let key = dot(normal, [-0.65, -0.45, 0.61]).max(0.0);
                let lit = luma * (0.22 + 1.35 * key + 0.45 * rim) * fg_boost;
                let v = to_u8(lit);
                [v, v, v]
            }
        }
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Configuration for [`DepthRelightEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DepthRelightConfig {
    /// Virtual lighting preset.
    pub preset: RelightPreset,
}

/// Estimates 3D surface normals from the depth map and applies virtual
/// directional lighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthRelightEffect {
    preset: RelightPreset,
}

impl DepthRelightEffect {
    /// Registered identifier for the depth-relighting effect.
    pub const ID: &'static str = "depth-relight";

    /// Constructs a depth-relighting effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthRelightConfig, DepthRelightEffect, RelightPreset};
    ///
    /// let effect = DepthRelightEffect::new(DepthRelightConfig::default());
    /// assert_eq!(effect.preset(), RelightPreset::Neon);
    /// ```
    #[must_use]
    pub const fn new(config: DepthRelightConfig) -> Self {
        Self {
            preset: config.preset,
        }
    }

    /// Returns the configured lighting preset.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{DepthRelightConfig, DepthRelightEffect, RelightPreset};
    ///
    /// let effect = DepthRelightEffect::new(DepthRelightConfig {
    ///     preset: RelightPreset::Studio,
    /// });
    /// assert_eq!(effect.preset(), RelightPreset::Studio);
    /// ```
    #[must_use]
    pub const fn preset(&self) -> RelightPreset {
        self.preset
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::DepthRelightEffect;
    ///
    /// assert_eq!(
    ///     DepthRelightEffect::static_descriptor().id.as_str(),
    ///     "depth-relight"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Depth Relighting".into(),
            description: "Computes 3D surface normals from depth and applies virtual lighting"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::Scene),
            parameters: vec![ParameterSpec::choice(
                "preset",
                "Lighting",
                "neon",
                &[
                    ("neon", "Neon"),
                    ("studio", "Studio"),
                    ("warm-rim", "Warm Rim"),
                    ("noir", "Noir"),
                ],
            )],
        }
    }
}

impl FrameEffect for DepthRelightEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        Some(BuiltInEffect::DepthRelight(DepthRelightConfig {
            preset: self.preset,
        }))
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let depth = &depth;
        let dims = input.dimensions();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let norm_depth = depth.normalised_inverse_depth(None);
        let gradient_scale = 26.0_f32;

        let mut out = vec![0_u8; sharp.len()];
        for y in 0..h {
            let upper_y = y.saturating_sub(1);
            let lower_y = (y + 1).min(h - 1);
            for x in 0..w {
                let left_x = x.saturating_sub(1);
                let right_x = (x + 1).min(w - 1);

                let idx = y * w + x;
                let dx =
                    (norm_depth[y * w + right_x] - norm_depth[y * w + left_x]) * gradient_scale;
                let dy =
                    (norm_depth[lower_y * w + x] - norm_depth[upper_y * w + x]) * gradient_scale;
                let nx = -dx;
                let ny = -dy;
                let nz = 1.0_f32;
                let inv_len = (nx * nx + ny * ny + nz * nz).sqrt().recip();
                let normal = [nx * inv_len, ny * inv_len, nz * inv_len];

                let offset = idx * 3;
                let src = [sharp[offset], sharp[offset + 1], sharp[offset + 2]];
                let rgb = self.preset.shade(src, normal, norm_depth[idx]);
                out[offset..offset + 3].copy_from_slice(&rgb);
            }
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`DepthRelightEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct DepthRelightEffectFactory;

impl EffectFactory for DepthRelightEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        DepthRelightEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &DepthRelightEffect::static_descriptor())?;
        let preset = params.parse::<RelightPreset>("preset")?;
        Ok(Box::new(DepthRelightEffect::new(DepthRelightConfig {
            preset,
        })))
    }
}

/// Stereo separation strength for [`Anaglyph3dEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnaglyphStrength {
    /// Gentle 3D separation.
    Subtle,
    /// Comfortable default stereo depth.
    #[default]
    Medium,
    /// Exaggerated pop-out stereo separation.
    Strong,
}

/// Parses a stereo strength preset (`subtle`, `medium`, or `strong`).
///
/// # Errors
///
/// Returns [`InvalidValue`] for unknown names.
///
/// # Examples
///
/// ```
/// use dp2_core::AnaglyphStrength;
///
/// assert_eq!(
///     "strong".parse::<AnaglyphStrength>()?,
///     AnaglyphStrength::Strong
/// );
/// # Ok::<(), dp2_core::InvalidValue>(())
/// ```
impl FromStr for AnaglyphStrength {
    type Err = InvalidValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.to_ascii_lowercase().as_str() {
            "subtle" => Ok(Self::Subtle),
            "medium" => Ok(Self::Medium),
            "strong" => Ok(Self::Strong),
            _ => Err(InvalidValue::new(raw, "subtle, medium or strong")),
        }
    }
}

impl AnaglyphStrength {
    /// The largest horizontal shift between the two eyes' views, as a
    /// fraction of the frame's width.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::AnaglyphStrength;
    ///
    /// assert!(
    ///     AnaglyphStrength::Strong.max_shift_fraction()
    ///         > AnaglyphStrength::Subtle.max_shift_fraction()
    /// );
    /// ```
    #[must_use]
    pub const fn max_shift_fraction(self) -> f32 {
        match self {
            Self::Subtle => 0.012,
            Self::Medium => 0.022,
            Self::Strong => 0.036,
        }
    }
}

/// Configuration for [`Anaglyph3dEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Anaglyph3dConfig {
    /// Stereo disparity strength.
    pub strength: AnaglyphStrength,
}

/// Synthesises a stereoscopic red-cyan 3D anaglyph image from a single camera
/// feed and its live depth map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anaglyph3dEffect {
    strength: AnaglyphStrength,
}

impl Anaglyph3dEffect {
    /// Registered identifier for the 3D anaglyph effect.
    pub const ID: &'static str = "anaglyph-3d";

    /// Constructs a 3D anaglyph effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Anaglyph3dConfig, Anaglyph3dEffect, AnaglyphStrength};
    ///
    /// let effect = Anaglyph3dEffect::new(Anaglyph3dConfig::default());
    /// assert_eq!(effect.strength(), AnaglyphStrength::Medium);
    /// ```
    #[must_use]
    pub const fn new(config: Anaglyph3dConfig) -> Self {
        Self {
            strength: config.strength,
        }
    }

    /// Returns the configured stereo strength.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Anaglyph3dConfig, Anaglyph3dEffect, AnaglyphStrength};
    ///
    /// let effect = Anaglyph3dEffect::new(Anaglyph3dConfig {
    ///     strength: AnaglyphStrength::Strong,
    /// });
    /// assert_eq!(effect.strength(), AnaglyphStrength::Strong);
    /// ```
    #[must_use]
    pub const fn strength(&self) -> AnaglyphStrength {
        self.strength
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::Anaglyph3dEffect;
    ///
    /// assert_eq!(
    ///     Anaglyph3dEffect::static_descriptor().id.as_str(),
    ///     "anaglyph-3d"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "3D Anaglyph".into(),
            description: "Synthesizes a red-cyan stereoscopic 3D image from live depth".into(),
            requires_depth: true,
            group: Some(EffectGroup::Scene),
            parameters: vec![ParameterSpec::choice(
                "strength",
                "3D Depth",
                "medium",
                &[
                    ("subtle", "Subtle"),
                    ("medium", "Medium"),
                    ("strong", "Strong"),
                ],
            )],
        }
    }
}

impl FrameEffect for Anaglyph3dEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        Some(BuiltInEffect::Anaglyph3d(Anaglyph3dConfig {
            strength: self.strength,
        }))
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "horizontal stereo pixel offset is clamped within [0, width - 1]"
    )]
    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let depth = &depth;
        let dims = input.dimensions();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let norm_depth = depth.normalised_inverse_depth(None);
        let max_shift = (w as f32) * self.strength.max_shift_fraction();
        let max_x = (w - 1) as isize;

        let mut out = vec![0_u8; sharp.len()];
        for y in 0..h {
            let row_px = y * w;
            for x in 0..w {
                let idx = row_px + x;
                let disparity = ((norm_depth[idx] - 0.5) * max_shift).round() as isize;
                let left_x = (x as isize + disparity).clamp(0, max_x) as usize;
                let right_x = (x as isize - disparity).clamp(0, max_x) as usize;

                let left_off = (row_px + left_x) * 3;
                let right_off = (row_px + right_x) * 3;
                let out_off = idx * 3;

                out[out_off] = sharp[left_off];
                out[out_off + 1] = sharp[right_off + 1];
                out[out_off + 2] = sharp[right_off + 2];
            }
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`Anaglyph3dEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Anaglyph3dEffectFactory;

impl EffectFactory for Anaglyph3dEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        Anaglyph3dEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &Anaglyph3dEffect::static_descriptor())?;
        let strength = params.parse::<AnaglyphStrength>("strength")?;
        Ok(Box::new(Anaglyph3dEffect::new(Anaglyph3dConfig {
            strength,
        })))
    }
}

/// Configuration for [`SplitViewEffect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SplitViewConfig {
    /// Colour palette used for the right-hand depth half.
    pub colormap: Colormap,
}

/// Renders the original video on the left half and the colour-mapped depth map
/// on the right half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitViewEffect {
    colormap: Colormap,
}

impl SplitViewEffect {
    /// Registered identifier for the split-view comparison effect.
    pub const ID: &'static str = "split-view";

    /// Constructs a split-view comparison effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Colormap, SplitViewConfig, SplitViewEffect};
    ///
    /// let effect = SplitViewEffect::new(SplitViewConfig::default());
    /// assert_eq!(effect.colormap(), Colormap::Turbo);
    /// ```
    #[must_use]
    pub const fn new(config: SplitViewConfig) -> Self {
        Self {
            colormap: config.colormap,
        }
    }

    /// Returns the colour palette used for the depth half.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Colormap, SplitViewConfig, SplitViewEffect};
    ///
    /// let effect = SplitViewEffect::new(SplitViewConfig {
    ///     colormap: Colormap::Viridis,
    /// });
    /// assert_eq!(effect.colormap(), Colormap::Viridis);
    /// ```
    #[must_use]
    pub const fn colormap(&self) -> Colormap {
        self.colormap
    }

    /// Returns static metadata for this effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SplitViewEffect;
    ///
    /// assert_eq!(
    ///     SplitViewEffect::static_descriptor().id.as_str(),
    ///     "split-view"
    /// );
    /// ```
    #[must_use]
    pub fn static_descriptor() -> EffectDescriptor {
        EffectDescriptor {
            id: EffectId::new(Self::ID),
            name: "Split View".into(),
            description: "Shows the original feed on the left and the live depth map on the right"
                .into(),
            requires_depth: true,
            group: Some(EffectGroup::DepthView),
            parameters: vec![colormap_spec()],
        }
    }
}

impl FrameEffect for SplitViewEffect {
    fn descriptor(&self) -> EffectDescriptor {
        Self::static_descriptor()
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        Some(BuiltInEffect::SplitView(SplitViewConfig {
            colormap: self.colormap,
        }))
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let (sharp, depth) = require_depth(input, depth)?;
        let depth = &depth;
        let dims = input.dimensions();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let split_x = w / 2;
        let divider_start = if w >= 4 { split_x - 1 } else { split_x };
        let norm_depth = depth.normalised_inverse_depth(None);

        let mut out = sharp;
        for y in 0..h {
            let row_px = y * w;
            for x in divider_start..w {
                let idx = row_px + x;
                let offset = idx * 3;
                let rgb = if x <= split_x {
                    [245, 248, 255]
                } else {
                    self.colormap.sample(norm_depth[idx])
                };
                out[offset..offset + 3].copy_from_slice(&rgb);
            }
        }

        output_frame(input, &out)
    }
}

/// Built-in factory for [`SplitViewEffect`].
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SplitViewEffectFactory;

impl EffectFactory for SplitViewEffectFactory {
    fn descriptor(&self) -> EffectDescriptor {
        SplitViewEffect::static_descriptor()
    }

    fn build(&self, config: &EffectConfig) -> Result<Box<dyn FrameEffect>, EffectError> {
        let params = custom_params(config, &SplitViewEffect::static_descriptor())?;
        let colormap = params.parse::<Colormap>("colormap")?;
        Ok(Box::new(SplitViewEffect::new(SplitViewConfig { colormap })))
    }
}
