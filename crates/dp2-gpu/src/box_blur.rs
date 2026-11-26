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

const HORIZONTAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/box_blur_horizontal.spv"));
const VERTICAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/box_blur_vertical.spv"));
const WORKGROUP: usize = 64;

/// Blurs a frame's packed pixels on the GPU, as `box_blur_rgb8` in
/// `dp2-core` does: a horizontal and a vertical pass, twice. The effect
/// passes record the blur before their own shader and read the result from
/// [`BoxBlur::output`].
pub(crate) struct BoxBlur {
    // Fields drop in this order.
    horizontal: Pipeline,
    vertical: Pipeline,
    /// The four passes' bindings, in order: the source into `first`, `first`
    /// into `second`, `second` into `first`, and `first` into `output`.
    steps: [DescriptorSet; 4],
    _first: HostBuffer,
    _second: HostBuffer,
    output: HostBuffer,
    settings: HostBuffer,
    dimensions: Dimensions,
    groups: u32,
}

impl BoxBlur {
    /// Builds the blur for frames of `dimensions` in `source`.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        dimensions: Dimensions,
        source: vk::Buffer,
    ) -> Result<Self, GpuError> {
        let len = dimensions.pixel_count() * 4;
        let pixels =
            |purpose| HostBuffer::new(context, len, vk::BufferUsageFlags::STORAGE_BUFFER, purpose);
        let first = pixels(MemoryPurpose::Readback)?;
        let second = pixels(MemoryPurpose::Readback)?;
        let output = pixels(MemoryPurpose::Readback)?;
        let settings = HostBuffer::new(
            context,
            4 * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let step = |from: vk::Buffer, to: vk::Buffer| {
            DescriptorSet::new(
                context,
                &[
                    Binding::Storage(from),
                    Binding::Storage(to),
                    Binding::Uniform(settings.buffer),
                ],
            )
        };
        let steps = [
            step(source, first.buffer)?,
            step(first.buffer, second.buffer)?,
            step(second.buffer, first.buffer)?,
            step(first.buffer, output.buffer)?,
        ];
        Ok(Self {
            horizontal: Pipeline::new(context, &steps[0], HORIZONTAL)?,
            vertical: Pipeline::new(context, &steps[1], VERTICAL)?,
            steps,
            _first: first,
            _second: second,
            output,
            settings,
            dimensions,
            groups: u32::try_from(dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
        })
    }

    /// Makes the blur read the pixels in `source` from the next submission.
    ///
    /// # Safety
    ///
    /// No submission that uses the blur may be pending, and `source` must
    /// be a live storage buffer of the blur's device.
    pub(crate) unsafe fn set_source(&self, device: &ash::Device, source: vk::Buffer) {
        // SAFETY: the caller's guarantees are the binding's.
        unsafe { self.steps[0].set_storage(device, 0, source) };
    }

    /// Sets the radius for the next submission.
    pub(crate) fn set_radius(&mut self, radius: u32) {
        let words = [self.dimensions.width(), self.dimensions.height(), radius, 0];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.settings.write(0, &bytes);
    }

    /// The buffer that contains the blurred pixels after the recorded
    /// commands have run.
    pub(crate) const fn output(&self) -> vk::Buffer {
        self.output.buffer
    }

    /// Records the four passes. The caller adds a barrier before reading
    /// [`BoxBlur::output`].
    pub(crate) fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let pipelines = [
            &self.horizontal,
            &self.vertical,
            &self.horizontal,
            &self.vertical,
        ];
        for (index, (pipeline, step)) in pipelines.iter().zip(&self.steps).enumerate() {
            if index > 0 {
                let barriers = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                // SAFETY: the command buffer is recording.
                unsafe {
                    device.cmd_pipeline_barrier(
                        command_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barriers,
                        &[],
                        &[],
                    );
                }
            }
            pipeline.record_dispatch(device, command_buffer, step, [self.groups, 1, 1]);
        }
    }
}
