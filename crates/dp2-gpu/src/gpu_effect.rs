// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, Mutex, PoisonError};

use dp2_core::{
    BuiltInEffect, DepthFollower, DepthMap, Dimensions, EffectDescriptor, EffectError, FrameEffect,
    MotionCompensation, OutputPreviewDemand, PixelFormat, VideoFrame,
};
use tracing::{debug, warn};

use crate::{
    AnaglyphPass, BackgroundBlurPass, BackgroundReplacePass, ColourPopPass, ContoursPass,
    DepthInput, DepthMapPass, DepthOfFieldPass, FogPass, Frame, FrameLayout, GpuContext, GpuError,
    GpuFrame, LazyGpuContext, PassInput, RelightPass, SplitViewPass,
    effect_pass::PreviewThumbnails,
};

/// How a [`GpuEffect`] runs its passes.
#[derive(Debug, Clone, Default)]
pub struct GpuEffectOptions {
    /// The watchers of the output preview. The effect makes a preview
    /// thumbnail of an output frame only while the demand has a watcher, so
    /// no thumbnail is rendered while no preview of the output is shown.
    /// Without a demand, every output frame gets a thumbnail.
    pub preview_demand: Option<OutputPreviewDemand>,
    /// The setting that says whether the effect moves each depth map to the
    /// frame that it applies the map to, as
    /// `docs/motion-compensated-depth.md` describes. The map has to say
    /// which frame it describes. Without a setting, the effect applies each
    /// map as it is.
    pub motion_compensation: Option<MotionCompensation>,
}

/// A built-in effect that runs on the GPU and falls back to its CPU
/// implementation. The GPU handles RGBA and BGRA frames that come with a
/// depth map, which it resizes to the frame when the map has another size.
/// Other frames, effects that are not built in, and every frame after a GPU
/// failure use the CPU implementation.
pub struct GpuEffect {
    cpu: Box<dyn FrameEffect>,
    built_in: Option<BuiltInEffect>,
    context: Arc<LazyGpuContext>,
    options: GpuEffectOptions,
    pass: Mutex<PassState>,
    /// Moves depth maps for the frames that the CPU implementation handles.
    follower: Mutex<DepthFollower>,
}

/// The pass for the most recent kind of frame.
enum PassState {
    Unbuilt,
    Built {
        layout: FrameLayout,
        dimensions: Dimensions,
        pass: Box<EffectPass>,
    },
    /// A pass failed, so the effect uses the CPU from then on.
    Failed,
}

/// The GPU pass for each built-in effect.
enum EffectPass {
    DepthMap(DepthMapPass),
    DepthOfField(DepthOfFieldPass),
    BackgroundBlur(BackgroundBlurPass),
    BackgroundReplace(BackgroundReplacePass),
    ColourPop(ColourPopPass),
    DepthFog(FogPass),
    DepthContours(ContoursPass),
    DepthRelight(RelightPass),
    Anaglyph3d(AnaglyphPass),
    SplitView(SplitViewPass),
}

impl EffectPass {
    fn new(
        context: &Arc<GpuContext>,
        built_in: &BuiltInEffect,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(match built_in {
            BuiltInEffect::DepthMap(_) => {
                Self::DepthMap(DepthMapPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::DepthOfField(_) => {
                Self::DepthOfField(DepthOfFieldPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::BackgroundBlur(_) => {
                Self::BackgroundBlur(BackgroundBlurPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::BackgroundReplace(_) => {
                Self::BackgroundReplace(BackgroundReplacePass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::ColourPop(_) => {
                Self::ColourPop(ColourPopPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::DepthFog(_) => {
                Self::DepthFog(FogPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::DepthContours(_) => {
                Self::DepthContours(ContoursPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::DepthRelight(_) => {
                Self::DepthRelight(RelightPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::Anaglyph3d(_) => {
                Self::Anaglyph3d(AnaglyphPass::new(context, layout, dimensions)?)
            }
            BuiltInEffect::SplitView(_) => {
                Self::SplitView(SplitViewPass::new(context, layout, dimensions)?)
            }
        })
    }

    /// The pass, as something that can leave out preview thumbnails.
    fn thumbnails(&mut self) -> &mut dyn PreviewThumbnails {
        match self {
            Self::DepthMap(pass) => pass,
            Self::DepthOfField(pass) => pass,
            Self::BackgroundBlur(pass) => pass,
            Self::BackgroundReplace(pass) => pass,
            Self::ColourPop(pass) => pass,
            Self::DepthFog(pass) => pass,
            Self::DepthContours(pass) => pass,
            Self::DepthRelight(pass) => pass,
            Self::Anaglyph3d(pass) => pass,
            Self::SplitView(pass) => pass,
        }
    }

    /// Runs the pass on `input` and returns the output frame, in the
    /// input's layout.
    fn run(
        &mut self,
        built_in: &BuiltInEffect,
        input: PassInput<'_>,
        depth: DepthInput<'_>,
    ) -> Result<GpuFrame, GpuError> {
        match (self, built_in) {
            (Self::DepthMap(pass), BuiltInEffect::DepthMap(config)) => pass.run(depth, config),
            (Self::DepthOfField(pass), BuiltInEffect::DepthOfField(config)) => {
                pass.run(input, depth, config)
            }
            (Self::BackgroundBlur(pass), BuiltInEffect::BackgroundBlur(config)) => {
                pass.run(input, depth, config)
            }
            (Self::BackgroundReplace(pass), BuiltInEffect::BackgroundReplace(config)) => {
                pass.run(input, depth, config)
            }
            (Self::ColourPop(pass), BuiltInEffect::ColourPop(config)) => {
                pass.run(input, depth, config)
            }
            (Self::DepthFog(pass), BuiltInEffect::DepthFog(config)) => {
                pass.run(input, depth, config)
            }
            (Self::DepthContours(pass), BuiltInEffect::DepthContours(config)) => {
                pass.run(input, depth, config)
            }
            (Self::DepthRelight(pass), BuiltInEffect::DepthRelight(config)) => {
                pass.run(input, depth, config)
            }
            (Self::Anaglyph3d(pass), BuiltInEffect::Anaglyph3d(config)) => {
                pass.run(input, depth, config)
            }
            (Self::SplitView(pass), BuiltInEffect::SplitView(config)) => {
                pass.run(input, depth, config)
            }
            _ => Err(GpuError::PassMismatch),
        }
    }
}

impl GpuEffect {
    /// Wraps `effect` so that it runs on the GPU of `context`, which opens
    /// when the effect first sees a frame with depth.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{EffectConfig, EffectRegistry};
    /// use dp2_gpu::{GpuEffect, GpuPolicy, LazyGpuContext};
    ///
    /// let context = Arc::new(LazyGpuContext::new(GpuPolicy::Hardware));
    /// let registry = EffectRegistry::with_builtin_effects()
    ///     .with_decorator(move |effect| GpuEffect::wrap(&context, effect));
    /// let _effect = registry.build(&EffectConfig::Passthrough)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn wrap(
        context: &Arc<LazyGpuContext>,
        effect: Box<dyn FrameEffect>,
    ) -> Box<dyn FrameEffect> {
        Self::wrap_with(context, &GpuEffectOptions::default(), effect)
    }

    /// Wraps `effect` as [`GpuEffect::wrap`] does, with `options`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{EffectConfig, EffectRegistry, MotionCompensation, OutputPreviewDemand};
    /// use dp2_gpu::{GpuEffect, GpuEffectOptions, GpuPolicy, LazyGpuContext};
    ///
    /// let context = Arc::new(LazyGpuContext::new(GpuPolicy::Hardware));
    /// let options = GpuEffectOptions {
    ///     preview_demand: Some(OutputPreviewDemand::default()),
    ///     motion_compensation: Some(MotionCompensation::new(true)),
    /// };
    /// let registry = EffectRegistry::with_builtin_effects()
    ///     .with_decorator(move |effect| GpuEffect::wrap_with(&context, &options, effect));
    /// let _effect = registry.build(&EffectConfig::Passthrough)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn wrap_with(
        context: &Arc<LazyGpuContext>,
        options: &GpuEffectOptions,
        effect: Box<dyn FrameEffect>,
    ) -> Box<dyn FrameEffect> {
        let built_in = effect.built_in();
        if built_in.is_none() {
            return effect;
        }
        Box::new(Self {
            cpu: effect,
            built_in,
            context: Arc::clone(context),
            options: options.clone(),
            pass: Mutex::new(PassState::Unbuilt),
            follower: Mutex::default(),
        })
    }

    /// Runs the effect on the GPU, building a pass when the frame's layout
    /// or size changed. A frame that is already on the pass's device is
    /// read where it is, and other frames are uploaded.
    fn run_on_gpu(
        &self,
        built_in: &BuiltInEffect,
        layout: FrameLayout,
        input: &VideoFrame,
        depth: &DepthMap,
    ) -> Result<Option<GpuFrame>, GpuError> {
        let mut state = self.pass.lock().unwrap_or_else(PoisonError::into_inner);
        let dimensions = input.dimensions();
        let reusable = matches!(
            &*state,
            PassState::Built { layout: built_layout, dimensions: built_dimensions, .. }
                if *built_layout == layout && *built_dimensions == dimensions
        );
        if matches!(*state, PassState::Failed) {
            return Ok(None);
        }
        let Some(context) = self.context.get() else {
            return Ok(None);
        };
        if !reusable {
            *state = PassState::Built {
                layout,
                dimensions,
                pass: Box::new(EffectPass::new(context, built_in, layout, dimensions)?),
            };
        }
        let PassState::Built { pass, .. } = &mut *state else {
            return Ok(None);
        };
        pass.thumbnails().set_thumbnails(
            self.options
                .preview_demand
                .as_ref()
                .is_none_or(OutputPreviewDemand::is_watched),
        );
        let on_device = input
            .device()
            .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
            .filter(|gpu| gpu.is_on(context));
        let depth = if self.moves_depth() {
            DepthInput::Tracked {
                map: depth,
                frame: input.sequence(),
            }
        } else {
            DepthInput::Map(depth)
        };
        let Some(gpu) = on_device else {
            let frame = Frame::new(layout, dimensions, input.data()?)?;
            return Ok(Some(pass.run(built_in, frame.into(), depth)?));
        };
        let output = pass.run(built_in, PassInput::Gpu(gpu), depth)?;
        output.keep_until_written(input.clone());
        Ok(Some(output))
    }

    /// Whether the effect moves each depth map to the frame that it applies
    /// the map to.
    fn moves_depth(&self) -> bool {
        self.options
            .motion_compensation
            .as_ref()
            .is_some_and(MotionCompensation::is_on)
    }

    /// Returns `depth` moved to `input` for the CPU implementation, or
    /// `None` when the map is to be used as it is. The depth map visualiser
    /// shows each map as the model returned it, on the CPU as on the GPU.
    fn moved_on_cpu(&self, input: &VideoFrame, depth: &DepthMap) -> Option<DepthMap> {
        if !self.moves_depth() || matches!(self.built_in, Some(BuiltInEffect::DepthMap(_))) {
            return None;
        }
        let mut follower = self.follower.lock().unwrap_or_else(PoisonError::into_inner);
        follower
            .follow(input, depth)
            .inspect_err(|err| debug!(error = %err, "could not follow the frame's movement"))
            .ok()
            .flatten()
    }

    fn fail(&self, err: &GpuError) {
        warn!(
            effect = %self.cpu.descriptor().id,
            error = %err,
            "running the effect on the CPU, because its GPU pass failed"
        );
        *self.pass.lock().unwrap_or_else(PoisonError::into_inner) = PassState::Failed;
    }
}

impl FrameEffect for GpuEffect {
    fn descriptor(&self) -> EffectDescriptor {
        self.cpu.descriptor()
    }

    fn requires_depth(&self) -> bool {
        self.cpu.requires_depth()
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        let layout = match input.format() {
            PixelFormat::Rgba8 => Some(FrameLayout::Rgba8),
            PixelFormat::Bgra8 => Some(FrameLayout::Bgra8),
            PixelFormat::Rgb8 | PixelFormat::Bgr8 => None,
        };
        if let (Some(built_in), Some(layout), Some(depth)) = (&self.built_in, layout, depth) {
            match self.run_on_gpu(built_in, layout, input, depth) {
                Ok(Some(output)) => {
                    return Ok(VideoFrame::on_device(
                        Arc::new(output),
                        input.timestamp_ns(),
                        input.sequence(),
                    ));
                }
                Ok(None) => {}
                Err(err) => self.fail(&err),
            }
        }
        let moved = depth.and_then(|depth| self.moved_on_cpu(input, depth));
        self.cpu.apply(input, moved.as_ref().or(depth))
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        self.built_in.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use dp2_core::{EffectConfig, EffectId, EffectRegistry, LumaPyramid, MotionField};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::GpuPolicy;

    /// The background blur's CPU effect, which also records each depth map
    /// that it is given and returns the frame as it is.
    struct Recording {
        blur: Box<dyn FrameEffect>,
        seen: Arc<Mutex<Vec<DepthMap>>>,
    }

    impl FrameEffect for Recording {
        fn descriptor(&self) -> EffectDescriptor {
            self.blur.descriptor()
        }

        fn requires_depth(&self) -> bool {
            true
        }

        fn apply(
            &self,
            input: &VideoFrame,
            depth: Option<&DepthMap>,
        ) -> Result<VideoFrame, EffectError> {
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(depth.cloned());
            Ok(input.clone())
        }

        fn built_in(&self) -> Option<BuiltInEffect> {
            self.blur.built_in()
        }
    }

    /// A frame with detail at several scales, moved right by `shift` pixels.
    fn frame(sequence: u64, shift: i32) -> Result<VideoFrame, dp2_core::FrameError> {
        let dimensions = Dimensions::new(160, 96)?;
        let grey = |x: i32, y: i32| {
            let sum: u32 = [4, 8, 16, 32]
                .iter()
                .map(|size: &i32| {
                    let cell = x
                        .div_euclid(*size)
                        .cast_unsigned()
                        .wrapping_mul(0x9e37_79b9)
                        ^ y.div_euclid(*size)
                            .cast_unsigned()
                            .wrapping_mul(0x85eb_ca6b)
                        ^ size.cast_unsigned().wrapping_mul(0x27d4_eb2f);
                    u32::from((cell.wrapping_mul(0xc2b2_ae35) ^ (cell >> 15)).to_be_bytes()[1])
                })
                .sum();
            u8::try_from(sum / 4).unwrap_or(u8::MAX)
        };
        let pixels = (0..96)
            .flat_map(|y| (0..160).map(move |x| (x - shift, y)))
            .flat_map(|(x, y)| [grey(x, y), grey(x, y), grey(x, y), 255])
            .collect();
        VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, sequence, pixels)
    }

    /// Without a GPU the effect runs on the CPU, and there it moves each
    /// depth map as the GPU pass does, when the setting is on.
    #[rstest]
    #[case::on(true)]
    #[case::off(false)]
    fn an_effect_on_the_cpu_moves_its_depth_map_when_the_setting_is_on(
        #[case] on: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let blur = EffectRegistry::with_builtin_effects().build(&EffectConfig::Custom {
            id: EffectId::new("background-blur"),
            parameters: BTreeMap::new(),
        })?;
        let effect = GpuEffect::wrap_with(
            &Arc::new(LazyGpuContext::new(GpuPolicy::Off)),
            &GpuEffectOptions {
                preview_demand: None,
                motion_compensation: Some(MotionCompensation::new(on)),
            },
            Box::new(Recording {
                blur,
                seen: Arc::clone(&seen),
            }),
        );
        let (first, second) = (frame(1, 0)?, frame(2, 6)?);
        let map = DepthMap::new(
            first.dimensions(),
            (0..160 * 96)
                .map(|index| if index % 160 < 80 { 1.0 } else { 3.0 })
                .collect(),
            500.0,
        )?
        .describing(1);
        let moved = MotionField::between(&LumaPyramid::new(&second)?, &LumaPyramid::new(&first)?)
            .map(|field| field.warp(&map))
            .ok_or("the frames have the same size")?;

        effect.apply(&first, Some(&map))?;
        effect.apply(&second, Some(&map))?;

        let expected = if on { moved } else { map.clone() };
        assert_eq!(
            *seen.lock().unwrap_or_else(PoisonError::into_inner),
            [map, expected]
        );
        Ok(())
    }
}
