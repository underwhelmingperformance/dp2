// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use dp2_core::{Dimensions, PixelFormat, VideoFrame};
use dp2_gpu::{Frame, FrameLayout, GpuContext, GpuError, Preprocessor};
use ndarray::{Array4, ArrayView4};
use tracing::{info, warn};

use crate::frame_to_nchw_f32;

/// The model's input tensor: owned when the CPU made it, and borrowed from
/// the GPU pass's host-visible memory when the GPU made it.
pub(crate) enum PixelValues<'a> {
    Owned(Array4<f32>),
    Mapped(ArrayView4<'a, f32>),
}

impl PixelValues<'_> {
    pub(crate) fn view(&self) -> ArrayView4<'_, f32> {
        match self {
            Self::Owned(array) => array.view(),
            Self::Mapped(view) => view.view(),
        }
    }
}

/// Where the estimator makes the model's input tensor.
pub(crate) enum Preprocessing {
    Cpu,
    Gpu {
        context: Arc<GpuContext>,
        pass: Option<Box<CachedPass>>,
    },
}

/// A pass for the most recent kind of frame.
pub(crate) struct CachedPass {
    layout: FrameLayout,
    input: Dimensions,
    target: Dimensions,
    preprocessor: Preprocessor,
}

impl Preprocessing {
    /// Uses the GPU when Vulkan has a hardware device, and the CPU
    /// otherwise.
    pub(crate) fn detect() -> Self {
        match GpuContext::new() {
            Ok(context) if context.is_hardware() => {
                info!(
                    device = context.device_name(),
                    "preprocessing frames on the GPU"
                );
                Self::Gpu {
                    context,
                    pass: None,
                }
            }
            Ok(context) => {
                info!(
                    device = context.device_name(),
                    "preprocessing frames on the CPU, because the Vulkan device is not a GPU"
                );
                Self::Cpu
            }
            Err(err) => {
                info!(error = %err, "preprocessing frames on the CPU, because Vulkan is unavailable");
                Self::Cpu
            }
        }
    }

    /// The input tensor for `frame` at `target` size. When the GPU pass
    /// fails, the estimator uses the CPU from then on.
    pub(crate) fn pixel_values(
        &mut self,
        frame: &VideoFrame,
        target: Dimensions,
    ) -> PixelValues<'_> {
        let ran = match self {
            Self::Gpu { context, pass } => {
                layout(frame.format()).map(|layout| run(context, pass, layout, frame, target))
            }
            Self::Cpu => None,
        };
        match ran {
            Some(Ok(())) => {
                if let Self::Gpu {
                    pass: Some(cached), ..
                } = self
                    && let Ok(view) = ArrayView4::from_shape(
                        (1, 3, target.height() as usize, target.width() as usize),
                        cached.preprocessor.tensor(),
                    )
                {
                    return PixelValues::Mapped(view);
                }
            }
            Some(Err(err)) => {
                warn!(error = %err, "preprocessing frames on the CPU, because the GPU pass failed");
                *self = Self::Cpu;
            }
            None => {}
        }
        PixelValues::Owned(frame_to_nchw_f32(frame, target))
    }
}

/// The GPU layout for frames in `format`, if the GPU pass reads them.
/// Vulkan devices rarely support images with three bytes per pixel, so those
/// frames stay on the CPU.
fn layout(format: PixelFormat) -> Option<FrameLayout> {
    match format {
        PixelFormat::Rgba8 => Some(FrameLayout::Rgba8),
        PixelFormat::Bgra8 => Some(FrameLayout::Bgra8),
        PixelFormat::Rgb8 | PixelFormat::Bgr8 => None,
    }
}

/// Runs the pass for `frame`, building a new one when the layout or a size
/// changed.
fn run(
    context: &Arc<GpuContext>,
    pass: &mut Option<Box<CachedPass>>,
    layout: FrameLayout,
    frame: &VideoFrame,
    target: Dimensions,
) -> Result<(), GpuError> {
    let input = frame.dimensions();
    let reusable = pass.as_ref().is_some_and(|cached| {
        cached.layout == layout && cached.input == input && cached.target == target
    });
    if !reusable {
        *pass = Some(Box::new(CachedPass {
            layout,
            input,
            target,
            preprocessor: Preprocessor::new(context, layout, input, target)?,
        }));
    }
    if let Some(cached) = pass {
        cached
            .preprocessor
            .run(&Frame::new(layout, input, frame.data())?)?;
    }
    Ok(())
}
