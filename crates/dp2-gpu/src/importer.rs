// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use dp2_core::{
    CaptureFormat, CapturedFrame, CpuImporter, Dimensions, FrameImporter, ImportError, VideoFrame,
};
use tracing::warn;

use crate::{
    GpuContext, GpuError, LazyGpuContext, MemoryPurpose,
    gpu_frame::{FramePool, GpuFrame},
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::HostBuffer,
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/convert.spv"));
const WORKGROUP: usize = 64;
/// The binding of the output buffer, which changes for each frame.
const OUTPUT_BINDING: u32 = 2;

/// Imports captured buffers into RGBA frames on the GPU, and imports them on
/// the CPU when the machine has no GPU or the GPU fails.
pub struct GpuImporter {
    context: Arc<LazyGpuContext>,
    pass: Mutex<PassState>,
}

/// The conversion pass for the most recent kind of buffer.
enum PassState {
    Unbuilt,
    Built(Box<ConvertPass>),
    /// The GPU failed, so buffers are imported on the CPU from then on.
    Failed,
}

impl GpuImporter {
    /// An importer that converts buffers on the GPU of `context`, which
    /// opens when the first buffer arrives.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::{GpuImporter, LazyGpuContext};
    ///
    /// let _importer = GpuImporter::new(LazyGpuContext::shared());
    /// ```
    #[must_use]
    pub const fn new(context: Arc<LazyGpuContext>) -> Self {
        Self {
            context,
            pass: Mutex::new(PassState::Unbuilt),
        }
    }

    /// Converts `frame`, whose format and size use `pixels`, on the GPU,
    /// building a pass when the buffer's format or size changed. Returns
    /// `None` when the GPU is unavailable or has failed before.
    fn import_on_gpu(
        &self,
        frame: &CapturedFrame<'_>,
        pixels: &[u8],
    ) -> Result<Option<GpuFrame>, GpuError> {
        let mut state = self.pass.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*state, PassState::Failed) {
            return Ok(None);
        }
        let Some(context) = self.context.get() else {
            return Ok(None);
        };
        let reusable = matches!(&*state, PassState::Built(pass) if pass.accepts(frame));
        if !reusable {
            *state = PassState::Built(Box::new(ConvertPass::new(context, frame, pixels.len())?));
        }
        let PassState::Built(pass) = &mut *state else {
            return Ok(None);
        };
        pass.run(pixels).map(Some)
    }
}

impl FrameImporter for GpuImporter {
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
        let pixels = frame.pixels()?;
        match self.import_on_gpu(frame, pixels) {
            Ok(Some(converted)) => {
                return Ok(VideoFrame::on_device(
                    Arc::new(converted),
                    frame.timestamp_ns(),
                    frame.sequence(),
                ));
            }
            Ok(None) => {}
            Err(err) => {
                warn!(error = %err, "importing camera frames on the CPU, because the GPU failed");
                *self.pass.lock().unwrap_or_else(PoisonError::into_inner) = PassState::Failed;
            }
        }
        CpuImporter.import(frame)
    }
}

/// Converts buffers of one format and size into RGBA frames.
struct ConvertPass {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    source: HostBuffer,
    _settings: HostBuffer,
    frames: FramePool,
    context: Arc<GpuContext>,
    format: CaptureFormat,
    dimensions: Dimensions,
    stride: usize,
}

impl ConvertPass {
    /// Builds the pass for buffers like `frame`, whose format and size use
    /// `len` bytes.
    fn new(
        context: &Arc<GpuContext>,
        frame: &CapturedFrame<'_>,
        len: usize,
    ) -> Result<Self, GpuError> {
        let source = HostBuffer::new(
            context,
            len.next_multiple_of(4).max(4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let mut settings = HostBuffer::new(
            context,
            4 * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let dimensions = frame.dimensions();
        let words = [
            dimensions.width(),
            dimensions.height(),
            u32::try_from(frame.row_stride()).unwrap_or(u32::MAX),
            format_code(frame.format()),
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        settings.write(0, &bytes);
        let frames = FramePool::new(context, dimensions);
        let first = frames.take()?;
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(source.buffer),
                Binding::Uniform(settings.buffer),
                Binding::Storage(first.buffer()),
            ],
        )?;
        let pipeline = Pipeline::new(context, &descriptors, SHADER)?;
        Ok(Self {
            submission: Submission::record(context, |_, _| {})?,
            pipeline,
            descriptors,
            source,
            _settings: settings,
            frames,
            context: Arc::clone(context),
            format: frame.format(),
            dimensions,
            stride: frame.row_stride(),
        })
    }

    /// Whether this pass converts buffers like `frame`.
    fn accepts(&self, frame: &CapturedFrame<'_>) -> bool {
        frame.format() == self.format
            && frame.dimensions() == self.dimensions
            && frame.row_stride() == self.stride
    }

    /// Converts `pixels`, the bytes of a buffer that [`ConvertPass::accepts`].
    fn run(&mut self, pixels: &[u8]) -> Result<GpuFrame, GpuError> {
        self.source.write(0, pixels);
        let output = self.frames.take()?;
        let output_buffer = output.buffer();
        // SAFETY: the previous submission has finished, and the pooled
        // buffer lives until the frame that owns it drops.
        unsafe {
            self.descriptors
                .set_storage(self.context.device(), OUTPUT_BINDING, output_buffer);
        }
        let groups = [
            u32::try_from(self.dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
            1,
            1,
        ];
        let (pipeline, descriptors) = (&self.pipeline, &self.descriptors);
        self.submission.record_and_run(|device, command_buffer| {
            pipeline.record_dispatch(device, command_buffer, descriptors, groups);
            let to_host = [buffer_barrier(
                output_buffer,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ,
            )];
            // SAFETY: the command buffer is recording, and the buffer lives
            // until the frame drops.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &to_host,
                    &[],
                );
            }
        })?;
        Ok(GpuFrame::new(output, false, self.dimensions))
    }
}

/// The shader's code for `format`.
const fn format_code(format: CaptureFormat) -> u32 {
    match format {
        CaptureFormat::Rgba => 0,
        CaptureFormat::Rgbx => 1,
        CaptureFormat::Bgra => 2,
        CaptureFormat::Bgrx => 3,
        CaptureFormat::Rgb => 4,
        CaptureFormat::Bgr => 5,
        CaptureFormat::Yuy2 => 6,
        CaptureFormat::I420 => 7,
        CaptureFormat::Nv12 => 8,
    }
}
