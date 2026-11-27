// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use dp2_core::{Dimensions, FrameError, PixelFormat, VideoFrame};
use dp2_gpu::{Frame, FrameLayout, GpuContext, GpuError, GpuFrame, LazyGpuContext, Preprocessor};
use ndarray::{Array4, ArrayView4};
use tracing::warn;

use crate::{SharedTensor, frame_to_nchw_f32};

/// The model's input tensor: owned when the CPU made it, and borrowed from
/// the GPU pass's host-visible memory when the GPU made it, with the
/// DMA-BUF that contains it when the pass exports its memory.
pub(crate) enum PixelValues<'a> {
    Owned(Array4<f32>),
    Mapped {
        view: ArrayView4<'a, f32>,
        shared: Option<SharedTensor<'a>>,
    },
}

impl PixelValues<'_> {
    pub(crate) fn view(&self) -> ArrayView4<'_, f32> {
        match self {
            Self::Owned(array) => array.view(),
            Self::Mapped { view, .. } => view.view(),
        }
    }

    /// The DMA-BUF that contains the tensor, when there is one.
    pub(crate) const fn shared(&self) -> Option<SharedTensor<'_>> {
        match self {
            Self::Owned(_) => None,
            Self::Mapped { shared, .. } => *shared,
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
    /// Whether the session asked for the tensor in exported memory. The pass
    /// may still use host memory when the device cannot export it.
    exported: bool,
    preprocessor: Preprocessor,
}

impl Preprocessing {
    /// Uses the process's shared GPU context when it has a hardware device,
    /// and the CPU otherwise. The context logs which.
    pub(crate) fn detect() -> Self {
        match LazyGpuContext::shared().get() {
            Some(context) => Self::Gpu {
                context: Arc::clone(context),
                pass: None,
            },
            None => Self::Cpu,
        }
    }

    /// The input tensor for `frame` at `target` size, in memory that the GPU
    /// exports as a DMA-BUF when `exported` is true and the device can export
    /// it. When the GPU pass fails, the estimator uses the CPU from then on.
    pub(crate) fn pixel_values(
        &mut self,
        frame: &VideoFrame,
        target: Dimensions,
        exported: bool,
    ) -> Result<PixelValues<'_>, FrameError> {
        let ran = match self {
            Self::Gpu { context, pass } => layout(frame.format())
                .map(|layout| run(context, pass, layout, frame, target, exported)),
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
                    let shared = shared_tensor(&cached.preprocessor);
                    return Ok(PixelValues::Mapped { view, shared });
                }
            }
            Some(Err(err)) => {
                warn!(error = %err, "preprocessing frames on the CPU, because the GPU pass failed");
                *self = Self::Cpu;
            }
            None => {}
        }
        Ok(PixelValues::Owned(frame_to_nchw_f32(frame, target)?))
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

/// The DMA-BUF that contains the pass's tensor, when the pass exports it.
#[cfg(target_os = "linux")]
fn shared_tensor(preprocessor: &Preprocessor) -> Option<SharedTensor<'_>> {
    preprocessor
        .exported_tensor()
        .map(|memory| SharedTensor::new(memory.dma_buf(), memory.len()))
}

#[cfg(not(target_os = "linux"))]
const fn shared_tensor(_preprocessor: &Preprocessor) -> Option<SharedTensor<'_>> {
    None
}

/// Builds the pass for frames of `input` laid out as `layout`, with its
/// tensor in exported memory when `exported` is true and the device can
/// export it, and in host memory otherwise.
fn build(
    context: &Arc<GpuContext>,
    layout: FrameLayout,
    input: Dimensions,
    target: Dimensions,
    exported: bool,
) -> Result<Preprocessor, GpuError> {
    #[cfg(target_os = "linux")]
    if exported {
        match Preprocessor::new_exported(context, layout, input, target) {
            Ok(preprocessor) => return Ok(preprocessor),
            Err(err) => {
                warn!(error = %err, "preprocessing into host memory, because the GPU cannot export it");
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = exported;
    Preprocessor::new(context, layout, input, target)
}

/// Runs the pass for `frame`, building a new one when the layout, a size or
/// the kind of memory changed. A frame that is already on the pass's device
/// is read where it is, and other frames are read from host memory.
fn run(
    context: &Arc<GpuContext>,
    pass: &mut Option<Box<CachedPass>>,
    layout: FrameLayout,
    frame: &VideoFrame,
    target: Dimensions,
    exported: bool,
) -> Result<(), GpuError> {
    let input = frame.dimensions();
    let reusable = pass.as_ref().is_some_and(|cached| {
        cached.layout == layout
            && cached.input == input
            && cached.target == target
            && cached.exported == exported
    });
    if !reusable {
        *pass = Some(Box::new(CachedPass {
            layout,
            input,
            target,
            exported,
            preprocessor: build(context, layout, input, target, exported)?,
        }));
    }
    let Some(cached) = pass else {
        return Ok(());
    };
    let on_device = frame
        .device()
        .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        .filter(|gpu| gpu.is_on(context));
    match on_device {
        Some(gpu) => cached.preprocessor.run_gpu_frame(gpu)?,
        None => cached
            .preprocessor
            .run(&Frame::new(layout, input, frame.data()?)?)?,
    };
    Ok(())
}
