// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
};

use ash::vk;
use dp2_core::{
    CaptureFormat, CapturedFrame, CapturedPixels, CpuImporter, Dimensions, ErrorCause,
    FrameImporter, ImportError, VideoFrame,
};
use tracing::{info, warn};

use crate::{
    GpuContext, GpuError, LazyGpuContext, MemoryPurpose,
    dma_buf::{ImportedDmaBuf, MappedDmaBuf, inode, size as dma_buf_size},
    gpu_frame::{FRAME_READERS, FramePool, GpuFrame, frame_barrier},
    pass::{Binding, DescriptorSet, Pipeline, Submission},
    resources::HostBuffer,
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/convert.spv"));
const WORKGROUP: usize = 64;
/// The binding of the source buffer: the upload buffer or an imported
/// DMA-BUF.
const SOURCE_BINDING: u32 = 0;
/// The binding of the output buffer, which changes for each frame.
const OUTPUT_BINDING: u32 = 2;
/// The size of the shader's `Settings` uniform: six words, padded to a
/// multiple of 16 bytes.
const SETTINGS_LEN: usize = 32;

/// Imports captured buffers into RGBA frames on the GPU, and imports them on
/// the CPU when the machine has no GPU or the GPU fails. It reads mapped
/// buffers and, when the device can import them, linear DMA-BUFs.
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

    /// Converts `frame`, whose format and size use `len` bytes, on the GPU,
    /// building a pass when the buffer's format or size changed. Returns
    /// `None` when the GPU is unavailable or has failed before.
    fn import_on_gpu(
        &self,
        frame: &CapturedFrame<'_>,
        len: usize,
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
            *state = PassState::Built(Box::new(ConvertPass::new(context, frame, len)?));
        }
        let PassState::Built(pass) = &mut *state else {
            return Ok(None);
        };
        pass.run(frame.source(), len).map(Some)
    }

    /// Converts `frame`, whose format and size use `len` bytes, on the GPU.
    /// Returns `None` when the GPU is unavailable or fails, and imports on the
    /// CPU from the first failure onwards.
    fn convert(&self, frame: &CapturedFrame<'_>, len: usize) -> Option<VideoFrame> {
        match self.import_on_gpu(frame, len) {
            Ok(converted) => converted.map(|converted| {
                VideoFrame::on_device(Arc::new(converted), frame.timestamp_ns(), frame.sequence())
            }),
            Err(err) => {
                warn!(error = %err, "importing camera frames on the CPU, because the GPU failed");
                *self.pass.lock().unwrap_or_else(PoisonError::into_inner) = PassState::Failed;
                None
            }
        }
    }

    /// Uploads `decoded`, a frame that the CPU decoded into packed RGBA, to
    /// the GPU. Returns `decoded` itself when the GPU cannot take it.
    fn upload(&self, decoded: VideoFrame) -> VideoFrame {
        let uploaded = decoded.data().ok().and_then(|rgba| {
            let packed = CapturedFrame::new(
                decoded.dimensions(),
                CaptureFormat::Rgba,
                rgba,
                0,
                decoded.timestamp_ns(),
                decoded.sequence(),
            );
            self.convert(&packed, rgba.len())
        });
        uploaded.unwrap_or(decoded)
    }
}

/// Imports `frame`, whose format and size use `len` bytes, on the CPU, mapping
/// it first when it is a DMA-BUF.
fn import_on_cpu(frame: &CapturedFrame<'_>, len: usize) -> Result<VideoFrame, ImportError> {
    let CapturedPixels::DmaBuf(plane) = frame.source() else {
        return CpuImporter.import(frame);
    };
    let mapped = MappedDmaBuf::new(plane.fd(), plane.offset() + len)
        .map_err(|err| ImportError::DmaBuf(ErrorCause::new(err)))?;
    let bytes = &mapped.bytes()[plane.offset()..];
    CpuImporter.import(&CapturedFrame::new(
        frame.dimensions(),
        frame.format(),
        bytes,
        frame.stride(),
        frame.timestamp_ns(),
        frame.sequence(),
    ))
}

impl FrameImporter for GpuImporter {
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
        let len = frame.used_len()?;
        if let CapturedPixels::DmaBuf(plane) = frame.source() {
            // The producer reports the frame's offset and length. Check them
            // against the DMA-BUF itself before the GPU or the CPU reads it.
            let size = dma_buf_size(plane.fd())
                .map_err(|err| ImportError::DmaBuf(ErrorCause::new(err)))?;
            let available = usize::try_from(size)
                .unwrap_or(usize::MAX)
                .saturating_sub(plane.offset());
            if available < len {
                return Err(ImportError::BufferTooSmall {
                    format: frame.format(),
                    actual: available,
                    required: len,
                });
            }
        }
        if frame.format() == CaptureFormat::Mjpeg {
            let decoded = import_on_cpu(frame, len)?;
            return Ok(self.upload(decoded));
        }
        match self.convert(frame, len) {
            Some(converted) => Ok(converted),
            None => import_on_cpu(frame, len),
        }
    }

    fn accepts_dma_buf(&self) -> bool {
        self.context
            .get()
            .is_some_and(|context| context.external_memory().is_some())
    }
}

/// The most DMA-BUFs that a pass keeps imported. A camera has a few
/// buffers, so more imports than this mean that the buffers changed.
const MAX_IMPORTS: usize = 32;

/// Converts buffers of one format and size into RGBA frames.
struct ConvertPass {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    upload: HostBuffer,
    settings: HostBuffer,
    /// The camera's DMA-BUFs, imported once each and found by inode.
    imports: HashMap<u64, ImportedDmaBuf>,
    frames: FramePool,
    context: Arc<GpuContext>,
    format: CaptureFormat,
    /// The shader's code for the format.
    format_code: u32,
    dimensions: Dimensions,
    stride: usize,
    chroma_stride: usize,
}

impl ConvertPass {
    /// Builds the pass for buffers like `frame`, whose format and size use
    /// `len` bytes.
    fn new(
        context: &Arc<GpuContext>,
        frame: &CapturedFrame<'_>,
        len: usize,
    ) -> Result<Self, GpuError> {
        let format_code =
            format_code(frame.format()).ok_or(GpuError::UnsupportedCapture(frame.format()))?;
        let upload = HostBuffer::new(
            context,
            len.next_multiple_of(4).max(4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let settings = HostBuffer::new(
            context,
            SETTINGS_LEN,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let dimensions = frame.dimensions();
        let frames = FramePool::new(context, dimensions);
        let first = frames.take()?;
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(upload.buffer),
                Binding::Uniform(settings.buffer),
                Binding::Storage(first.buffer()),
            ],
        )?;
        let pipeline = Pipeline::new(context, &descriptors, SHADER)?;
        Ok(Self {
            submission: Submission::record(context, |_, _| {})?,
            pipeline,
            descriptors,
            upload,
            settings,
            imports: HashMap::new(),
            frames,
            context: Arc::clone(context),
            format: frame.format(),
            format_code,
            dimensions,
            stride: frame.row_stride(),
            chroma_stride: frame.chroma_stride(),
        })
    }

    /// Whether this pass converts buffers like `frame`.
    fn accepts(&self, frame: &CapturedFrame<'_>) -> bool {
        frame.format() == self.format
            && frame.dimensions() == self.dimensions
            && frame.row_stride() == self.stride
            && frame.chroma_stride() == self.chroma_stride
    }

    /// The buffer that contains a frame from `source`, the frame's offset in
    /// it, and whether another queue family owns it. Mapped bytes go through
    /// the upload buffer, and a DMA-BUF is imported when it first arrives.
    fn bind_source(
        &mut self,
        source: CapturedPixels<'_>,
        len: usize,
    ) -> Result<(vk::Buffer, usize, bool), GpuError> {
        match source {
            CapturedPixels::Mapped(data) => {
                self.upload.write(0, &data[..len]);
                Ok((self.upload.buffer, 0, false))
            }
            CapturedPixels::DmaBuf(plane) => {
                let inode = inode(plane.fd())?;
                if !self.imports.contains_key(&inode) {
                    if self.imports.len() >= MAX_IMPORTS {
                        self.imports.clear();
                    }
                    let imported = ImportedDmaBuf::new(&self.context, plane.fd())?;
                    info!(inode, "imported a camera DMA-BUF");
                    self.imports.insert(inode, imported);
                }
                let buffer = self
                    .imports
                    .get(&inode)
                    .map_or(vk::Buffer::null(), |imported| imported.buffer);
                Ok((buffer, plane.offset(), true))
            }
        }
    }

    /// Converts the `len` bytes of a buffer that [`ConvertPass::accepts`].
    fn run(&mut self, source: CapturedPixels<'_>, len: usize) -> Result<GpuFrame, GpuError> {
        let (source_buffer, offset, foreign) = self.bind_source(source, len)?;
        let words = [
            self.dimensions.width(),
            self.dimensions.height(),
            u32::try_from(self.stride).unwrap_or(u32::MAX),
            self.format_code,
            u32::try_from(offset).unwrap_or(u32::MAX),
            u32::try_from(self.chroma_stride).unwrap_or(u32::MAX),
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.settings.write(0, &bytes);
        let output = self.frames.take()?;
        let output_buffer = output.buffer();
        // SAFETY: the previous submission has finished, the source buffer is
        // the pass's own, and the pooled buffer lives until the frame that
        // owns it drops.
        unsafe {
            let device = self.context.device();
            self.descriptors
                .set_storage(device, SOURCE_BINDING, source_buffer);
            self.descriptors
                .set_storage(device, OUTPUT_BINDING, output_buffer);
        }
        let groups = [
            u32::try_from(self.dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
            1,
            1,
        ];
        let (pipeline, descriptors) = (&self.pipeline, &self.descriptors);
        let family = self.context.queue_family();
        self.submission.record_and_run(|device, command_buffer| {
            if foreign {
                record_ownership(
                    device,
                    command_buffer,
                    source_buffer,
                    Ownership::Acquire(family),
                );
            }
            pipeline.record_dispatch(device, command_buffer, descriptors, groups);
            if foreign {
                record_ownership(
                    device,
                    command_buffer,
                    source_buffer,
                    Ownership::Release(family),
                );
            }
            let to_readers = [frame_barrier(output_buffer)];
            // SAFETY: the command buffer is recording, and the buffer lives
            // until the frame drops.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    FRAME_READERS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &to_readers,
                    &[],
                );
            }
        })?;
        Ok(GpuFrame::new(output, false, self.dimensions))
    }
}

/// A transfer of a DMA-BUF between the device's queue family and the foreign
/// queue family. Vulkan uses the foreign queue family for every owner outside
/// Vulkan, such as the camera.
#[derive(Clone, Copy)]
enum Ownership {
    /// The queue family takes the buffer before the shader reads it.
    Acquire(u32),
    /// The queue family gives the buffer back after the shader read it.
    Release(u32),
}

/// Records the barrier for `transfer` of `buffer`, in a barrier call of its
/// own, because a call that includes the host stage cannot transfer
/// ownership.
fn record_ownership(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    transfer: Ownership,
) {
    let (barrier, src_stage, dst_stage) = match transfer {
        Ownership::Acquire(family) => (
            vk::BufferMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(family),
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        ),
        Ownership::Release(family) => (
            vk::BufferMemoryBarrier::default()
                .src_queue_family_index(family)
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT),
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        ),
    };
    let barriers = [barrier.buffer(buffer).size(vk::WHOLE_SIZE)];
    // SAFETY: the command buffer is recording, and the imported buffer lives
    // until the pass drops it, after the submission has finished.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &barriers,
            &[],
        );
    }
}

/// The shader's code for `format`, or `None` when the shader cannot convert
/// it.
const fn format_code(format: CaptureFormat) -> Option<u32> {
    match format {
        CaptureFormat::Rgba => Some(0),
        CaptureFormat::Rgbx => Some(1),
        CaptureFormat::Bgra => Some(2),
        CaptureFormat::Bgrx => Some(3),
        CaptureFormat::Rgb => Some(4),
        CaptureFormat::Bgr => Some(5),
        CaptureFormat::Yuy2 => Some(6),
        CaptureFormat::I420 => Some(7),
        CaptureFormat::Nv12 => Some(8),
        CaptureFormat::Mjpeg => None,
    }
}
