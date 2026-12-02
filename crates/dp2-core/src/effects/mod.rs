// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

mod blur;
mod creative;
mod helpers;
#[cfg(test)]
mod tests;

pub use blur::{
    BackdropStyle, BackgroundBlurConfig, BackgroundBlurEffect, BackgroundReplaceConfig,
    BackgroundReplaceEffect, DepthOfFieldConfig, DepthOfFieldEffect,
};
pub(crate) use blur::{
    BackgroundBlurEffectFactory, BackgroundReplaceEffectFactory, DepthOfFieldEffectFactory,
};
pub use creative::{
    Anaglyph3dConfig, Anaglyph3dEffect, AnaglyphStrength, ColourPopConfig, ColourPopEffect,
    ColourPopStyle, ContourSpacing, ContourStyle, DepthContoursConfig, DepthContoursEffect,
    DepthFogConfig, DepthFogEffect, DepthRelightConfig, DepthRelightEffect, FogDensity, FogTint,
    RelightPreset, SplitViewConfig, SplitViewEffect,
};
pub(crate) use creative::{
    Anaglyph3dEffectFactory, ColourPopEffectFactory, DepthContoursEffectFactory,
    DepthFogEffectFactory, DepthRelightEffectFactory, SplitViewEffectFactory,
};
pub use helpers::auto_subject_depth_meters;
