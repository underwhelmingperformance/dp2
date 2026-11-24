// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

mod blur;
mod creative;
mod helpers;
#[cfg(test)]
mod tests;

pub use blur::{
    BackdropStyle, BackgroundBlurConfig, BackgroundBlurEffect, BackgroundBlurEffectFactory,
    BackgroundReplaceConfig, BackgroundReplaceEffect, BackgroundReplaceEffectFactory,
    DepthOfFieldConfig, DepthOfFieldEffect, DepthOfFieldEffectFactory,
};
pub use creative::{
    Anaglyph3dConfig, Anaglyph3dEffect, Anaglyph3dEffectFactory, AnaglyphStrength, ColourPopConfig,
    ColourPopEffect, ColourPopEffectFactory, ColourPopStyle, ContourSpacing, ContourStyle,
    DepthContoursConfig, DepthContoursEffect, DepthContoursEffectFactory, DepthFogConfig,
    DepthFogEffect, DepthFogEffectFactory, DepthRelightConfig, DepthRelightEffect,
    DepthRelightEffectFactory, FogDensity, FogTint, RelightPreset, SplitViewConfig,
    SplitViewEffect, SplitViewEffectFactory,
};
pub use helpers::{auto_subject_depth_meters, box_blur_rgb8, parse_hex_rgb};
