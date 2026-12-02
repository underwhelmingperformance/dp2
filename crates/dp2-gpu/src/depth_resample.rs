// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use ash::vk;
use dp2_core::Dimensions;
use zerocopy::IntoBytes;

use crate::{
    GpuContext, GpuError, MemoryPurpose,
    pass::{Binding, DescriptorSet, Pipeline},
    resources::HostBuffer,
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_resample.spv"));
const WORKGROUP: usize = 64;

/// Resizes depth maps of one size to a frame's size on the GPU, as
/// `resize_depth_bilinear` in `dp2-core` does, into a buffer that another
/// pass's shaders read.
pub(crate) struct DepthResampler {
    // Fields drop in this order.
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    source: HostBuffer,
    _sizes: HostBuffer,
    source_dimensions: Dimensions,
    groups: u32,
}

impl DepthResampler {
    /// Builds a resampler from depth maps of `source` dimensions to
    /// `destination` dimensions, which writes into `target`: a buffer with
    /// room for one `f32` for each pixel of the destination.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        source_dimensions: Dimensions,
        destination: Dimensions,
        target: vk::Buffer,
    ) -> Result<Self, GpuError> {
        let source = HostBuffer::new(
            context,
            source_dimensions.pixel_count() * size_of::<f32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let words = [
            source_dimensions.width(),
            source_dimensions.height(),
            destination.width(),
            destination.height(),
        ];
        let mut sizes = HostBuffer::new(
            context,
            size_of_val(&words),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        sizes.write(0, words.as_bytes());
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(source.buffer),
                Binding::Storage(target),
                Binding::Uniform(sizes.buffer),
            ],
        )?;
        Ok(Self {
            pipeline: Pipeline::new(context, &descriptors, SHADER)?,
            descriptors,
            source,
            _sizes: sizes,
            source_dimensions,
            groups: u32::try_from(destination.pixel_count().div_ceil(WORKGROUP))
                .unwrap_or(u32::MAX),
        })
    }

    /// The dimensions of the depth maps that this resampler reads.
    pub(crate) const fn source_dimensions(&self) -> Dimensions {
        self.source_dimensions
    }

    /// The buffer that the resampler reads a depth map from, for a pass that
    /// writes the map on the GPU.
    pub(crate) const fn source_buffer(&self) -> vk::Buffer {
        self.source.buffer
    }

    /// Makes the resampler read depth maps from `source`, a buffer on the
    /// GPU with a depth map of the source dimensions, or from its own buffer
    /// for `None`.
    ///
    /// # Safety
    ///
    /// No submission that uses the resampler may be pending, and `source`
    /// must be a live storage buffer of the resampler's device, which lives
    /// until the submissions that read it have finished.
    #[expect(
        unsafe_code,
        reason = "Vulkan cannot check that a descriptor set is idle and that the buffer that it binds is live"
    )]
    pub(crate) unsafe fn read_from(&self, device: &ash::Device, source: Option<vk::Buffer>) {
        let source = source.unwrap_or(self.source.buffer);
        // SAFETY: the caller guarantees that the set is idle and that the
        // buffer is live.
        unsafe { self.descriptors.set_storage(device, 0, source) };
    }

    /// Uploads `values`, a depth map of the source dimensions, for the next
    /// submission to resize. The caller has waited for the submissions that
    /// read the previous map.
    pub(crate) fn write(&mut self, values: &[f32]) {
        self.source.write(0, values.as_bytes());
    }

    /// Records the resize into the target buffer.
    pub(crate) fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        self.pipeline.record_dispatch(
            device,
            command_buffer,
            &self.descriptors,
            [self.groups, 1, 1],
        );
    }
}
