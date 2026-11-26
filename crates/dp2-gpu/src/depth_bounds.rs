// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::Dimensions;

use crate::{
    GpuContext, GpuError, MemoryPurpose,
    pass::{Binding, DescriptorSet, Pipeline},
    resources::HostBuffer,
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_bounds.spv"));
const WORKGROUP: usize = 64;
/// The bit pattern of `+inf`, which starts the search for the nearest depth.
const INFINITY_BITS: u32 = 0x7f80_0000;

/// Finds the bit patterns of the nearest and farthest usable depths of
/// depth maps on the GPU, as `DepthMap::finite_bounds` in `dp2-core` finds
/// the depths, for the effect passes that colour depth. The nearest stays
/// `+inf` when no depth is usable.
pub(crate) struct DepthBounds {
    // Fields drop in this order.
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    result: HostBuffer,
    groups: u32,
}

impl DepthBounds {
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        dimensions: Dimensions,
        depth: vk::Buffer,
    ) -> Result<Self, GpuError> {
        let result = HostBuffer::new(
            context,
            2 * size_of::<u32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPurpose::Readback,
        )?;
        let descriptors = DescriptorSet::new(
            context,
            &[Binding::Storage(depth), Binding::Storage(result.buffer)],
        )?;
        Ok(Self {
            pipeline: Pipeline::new(context, &descriptors, SHADER)?,
            descriptors,
            result,
            groups: u32::try_from(dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
        })
    }

    /// The buffer that contains the nearest and then the farthest usable
    /// depth's bit pattern after the recorded commands have run.
    pub(crate) const fn result(&self) -> vk::Buffer {
        self.result.buffer
    }

    /// Records the search. The caller adds a barrier before reading
    /// [`DepthBounds::result`].
    pub(crate) fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let after_reset = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        // SAFETY: the command buffer is recording, and the result buffer was
        // created with TRANSFER_DST.
        unsafe {
            device.cmd_fill_buffer(command_buffer, self.result.buffer, 0, 4, INFINITY_BITS);
            device.cmd_fill_buffer(command_buffer, self.result.buffer, 4, 4, 0);
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &after_reset,
                &[],
                &[],
            );
        }
        self.pipeline.record_dispatch(
            device,
            command_buffer,
            &self.descriptors,
            [self.groups, 1, 1],
        );
    }
}
