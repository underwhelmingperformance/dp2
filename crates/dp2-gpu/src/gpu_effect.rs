// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, Mutex, PoisonError};

use dp2_core::{
    BuiltInEffect, DepthMap, Dimensions, EffectDescriptor, EffectError, FrameEffect, PixelFormat,
    VideoFrame,
};
use tracing::warn;

use crate::{
    AnaglyphPass, BackgroundBlurPass, BackgroundReplacePass, ColourPopPass, ContoursPass,
    DepthMapPass, DepthOfFieldPass, FogPass, Frame, FrameLayout, GpuContext, GpuError,
    LazyGpuContext, RelightPass, SplitViewPass,
};

/// A built-in effect that runs on the GPU and falls back to its CPU
/// implementation. The GPU handles RGBA and BGRA frames that come with a
/// depth map. Other frames, effects that are not built in, and every frame
/// after a GPU failure use the CPU implementation.
pub struct GpuEffect {
    cpu: Box<dyn FrameEffect>,
    built_in: Option<BuiltInEffect>,
    context: Arc<LazyGpuContext>,
    pass: Mutex<PassState>,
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
            BuiltInEffect::DepthMap(_) => Self::DepthMap(DepthMapPass::new(context, dimensions)?),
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

    /// Runs the pass and returns the output frame's bytes in the frame's
    /// layout.
    fn run(
        &mut self,
        built_in: &BuiltInEffect,
        frame: &Frame<'_>,
        depth: &[f32],
    ) -> Result<Vec<u8>, GpuError> {
        let bytes = match (self, built_in) {
            (Self::DepthMap(pass), BuiltInEffect::DepthMap(config)) => {
                let mut rgba = pass.run(depth, config)?.to_vec();
                // The depth-map pass writes RGBA, and the CPU effect writes
                // the frame's layout.
                if frame.layout() == FrameLayout::Bgra8 {
                    for pixel in rgba.as_chunks_mut::<4>().0 {
                        pixel.swap(0, 2);
                    }
                }
                return Ok(rgba);
            }
            (Self::DepthOfField(pass), BuiltInEffect::DepthOfField(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::BackgroundBlur(pass), BuiltInEffect::BackgroundBlur(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::BackgroundReplace(pass), BuiltInEffect::BackgroundReplace(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::ColourPop(pass), BuiltInEffect::ColourPop(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::DepthFog(pass), BuiltInEffect::DepthFog(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::DepthContours(pass), BuiltInEffect::DepthContours(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::DepthRelight(pass), BuiltInEffect::DepthRelight(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::Anaglyph3d(pass), BuiltInEffect::Anaglyph3d(config)) => {
                pass.run(frame, depth, config)?
            }
            (Self::SplitView(pass), BuiltInEffect::SplitView(config)) => {
                pass.run(frame, depth, config)?
            }
            _ => return Err(GpuError::PassMismatch),
        };
        Ok(bytes.to_vec())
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
    /// use dp2_gpu::{GpuEffect, LazyGpuContext};
    ///
    /// let context = Arc::new(LazyGpuContext::new(true));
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
        let built_in = effect.built_in();
        if built_in.is_none() {
            return effect;
        }
        Box::new(Self {
            cpu: effect,
            built_in,
            context: Arc::clone(context),
            pass: Mutex::new(PassState::Unbuilt),
        })
    }

    /// Runs the effect on the GPU, building a pass when the frame's layout
    /// or size changed.
    fn run_on_gpu(
        &self,
        built_in: &BuiltInEffect,
        layout: FrameLayout,
        input: &VideoFrame,
        depth: &DepthMap,
    ) -> Result<Option<Vec<u8>>, GpuError> {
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
        let frame = Frame::new(layout, dimensions, input.data()?)?;
        pass.run(built_in, &frame, depth.values_meters()).map(Some)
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
        if let (Some(built_in), Some(layout), Some(depth)) = (&self.built_in, layout, depth)
            && depth.dimensions() == input.dimensions()
        {
            match self.run_on_gpu(built_in, layout, input, depth) {
                Ok(Some(bytes)) => {
                    return Ok(VideoFrame::packed(
                        input.dimensions(),
                        input.format(),
                        input.timestamp_ns(),
                        input.sequence(),
                        bytes,
                    )?);
                }
                Ok(None) => {}
                Err(err) => self.fail(&err),
            }
        }
        self.cpu.apply(input, depth)
    }

    fn built_in(&self) -> Option<BuiltInEffect> {
        self.built_in.clone()
    }
}
