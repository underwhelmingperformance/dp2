// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::{Dimensions, PreviewWidth};

use crate::{
    GpuContext, GpuError, MemoryPurpose,
    gpu_frame::{FRAME_READERS, FramePool, PooledBuffer, frame_barrier},
    pass::{Binding, DescriptorSet, Pipeline},
    resources::HostBuffer,
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/thumbnail.spv"));
const WORKGROUP: usize = 64;

/// Downsamples each output frame of a pass to [`PreviewWidth::THUMBNAIL`] in
/// the pass's own submission, so a preview reads back only the thumbnail.
/// The pass records the downsample after its own shader and its barrier.
pub(crate) struct Thumbnailer {
    // Fields drop in this order.
    pipeline: Pipeline,
    // The pipeline layout references this set's layout even when an import
    // binds a freshly allocated set.
    descriptors: DescriptorSet,
    sizes: HostBuffer,
    frames: FramePool,
    dimensions: Dimensions,
    groups: u32,
}

pub(crate) struct PreparedThumbnail {
    descriptors: DescriptorSet,
    output: PooledBuffer,
}

impl PreparedThumbnail {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.output.buffer()
    }

    pub(crate) fn into_buffer(self) -> PooledBuffer {
        self.output
    }
}

impl Thumbnailer {
    /// A thumbnailer for frames of `source` dimensions in buffers like
    /// `first_source`, or `None` when such frames are no wider than a
    /// thumbnail, so a preview reads them directly.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        source: Dimensions,
        first_source: vk::Buffer,
    ) -> Result<Option<Self>, GpuError> {
        let width = PreviewWidth::THUMBNAIL.get();
        if source.width() <= width {
            return Ok(None);
        }
        // The same rounding as downsample_preview in dp2-core.
        let height =
            (u64::from(source.height()) * u64::from(width)).div_ceil(u64::from(source.width()));
        let dimensions = Dimensions::new(width, u32::try_from(height).unwrap_or(1).max(1))?;
        let words = [
            source.width(),
            source.height(),
            dimensions.width(),
            dimensions.height(),
        ];
        let mut sizes = HostBuffer::new(
            context,
            size_of_val(&words),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        sizes.write(0, &bytes);
        let frames = FramePool::new(context, dimensions);
        let first = frames.take()?;
        let descriptors = Self::descriptors(context, first_source, first.buffer(), sizes.buffer)?;
        Ok(Some(Self {
            pipeline: Pipeline::new(context, &descriptors, SHADER)?,
            descriptors,
            sizes,
            frames,
            dimensions,
            groups: u32::try_from(dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
        }))
    }

    /// The thumbnails' size.
    pub(crate) const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    fn descriptors(
        context: &Arc<GpuContext>,
        source: vk::Buffer,
        destination: vk::Buffer,
        sizes: vk::Buffer,
    ) -> Result<DescriptorSet, GpuError> {
        DescriptorSet::new(
            context,
            &[
                Binding::Storage(source),
                Binding::Storage(destination),
                Binding::Uniform(sizes),
            ],
        )
    }

    pub(crate) fn prepare_target(
        &self,
        context: &Arc<GpuContext>,
        source: vk::Buffer,
        target: vk::Buffer,
    ) -> Result<DescriptorSet, GpuError> {
        Self::descriptors(context, source, target, self.sizes.buffer)
    }

    pub(crate) fn prepare_with_new_descriptors(
        &self,
        context: &Arc<GpuContext>,
        source: vk::Buffer,
    ) -> Result<PreparedThumbnail, GpuError> {
        let output = self.frames.take()?;
        let descriptors = self.prepare_target(context, source, output.buffer())?;
        Ok(PreparedThumbnail {
            descriptors,
            output,
        })
    }

    /// Takes a buffer for the next thumbnail and makes the next submission
    /// read `source` and write the thumbnail into that buffer.
    ///
    /// # Safety
    ///
    /// No submission that uses the thumbnailer may be pending, and `source`
    /// must be a live storage buffer of the thumbnailer's device that lives
    /// until that submission has finished.
    pub(crate) unsafe fn prepare(
        &mut self,
        device: &ash::Device,
        source: vk::Buffer,
    ) -> Result<PooledBuffer, GpuError> {
        let thumbnail = self.frames.take()?;
        // SAFETY: the caller's guarantees cover `source`, and the thumbnail
        // buffer lives until the frame that owns it drops.
        unsafe {
            self.descriptors.set_storage(device, 0, source);
            self.descriptors.set_storage(device, 1, thumbnail.buffer());
        }
        Ok(thumbnail)
    }

    /// Records the downsample into `thumbnail` and the barrier that makes it
    /// visible to the thumbnail's readers. The caller records it after the
    /// barrier that makes its own output visible to compute shaders.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        thumbnail: vk::Buffer,
    ) {
        self.record_with_descriptors(device, command_buffer, &self.descriptors, thumbnail);
    }

    pub(crate) fn record_prepared(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        thumbnail: &PreparedThumbnail,
    ) {
        self.record_with_descriptors(
            device,
            command_buffer,
            &thumbnail.descriptors,
            thumbnail.buffer(),
        );
    }

    pub(crate) fn record_with_descriptors(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        descriptors: &DescriptorSet,
        thumbnail: vk::Buffer,
    ) {
        self.pipeline
            .record_dispatch(device, command_buffer, descriptors, [self.groups, 1, 1]);
        let to_readers = [frame_barrier(thumbnail)];
        // SAFETY: the command buffer is recording, and the thumbnail buffer
        // lives until the frame that owns it drops.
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
    }
}
