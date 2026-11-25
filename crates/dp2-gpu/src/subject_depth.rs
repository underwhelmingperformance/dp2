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
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::HostBuffer,
};

const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/statistics_count.spv"));
const SETUP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/statistics_setup.spv"));
const HISTOGRAM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/statistics_histogram.spv"));
const SELECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/statistics_select.spv"));
const FINISH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/statistics_finish.spv"));
const WORKGROUP: usize = 64;
/// The radix select's rounds of 11, 11 and 10 bits.
const ROUNDS: usize = 3;
/// The size of the shaders' `State`: three words for the two counts and the
/// round, nine for the queries' goals, prefixes and masks, and 2048 histogram
/// bins for each of the three queries.
const STATE_LEN: usize = (12 + 3 * 2048) * size_of::<u32>();

/// Finds the subject and background depths of depth maps on the GPU, as
/// `auto_subject_depth_meters` in `dp2-core` does, for the effect passes
/// that need them. The depths stay in a GPU buffer for those passes.
pub(crate) struct SubjectDepths {
    // Fields drop in this order.
    finish: Pipeline,
    select: Pipeline,
    histogram: Pipeline,
    setup: Pipeline,
    count: Pipeline,
    descriptors: DescriptorSet,
    state: HostBuffer,
    _region: HostBuffer,
    result: HostBuffer,
    groups: u32,
}

impl SubjectDepths {
    /// Builds the passes for depth maps of `dimensions` in `depth`.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        dimensions: Dimensions,
        depth: vk::Buffer,
    ) -> Result<Self, GpuError> {
        let state = HostBuffer::new(
            context,
            STATE_LEN,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPurpose::Readback,
        )?;
        let mut region = HostBuffer::new(
            context,
            6 * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        region.write(0, &region_bytes(dimensions));
        let result = HostBuffer::new(
            context,
            2 * size_of::<f32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?;
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(depth),
                Binding::Storage(state.buffer),
                Binding::Uniform(region.buffer),
                Binding::Storage(result.buffer),
            ],
        )?;
        Ok(Self {
            finish: Pipeline::new(context, &descriptors, FINISH)?,
            select: Pipeline::new(context, &descriptors, SELECT)?,
            histogram: Pipeline::new(context, &descriptors, HISTOGRAM)?,
            setup: Pipeline::new(context, &descriptors, SETUP)?,
            count: Pipeline::new(context, &descriptors, COUNT)?,
            descriptors,
            state,
            _region: region,
            result,
            groups: u32::try_from(dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
        })
    }

    /// The buffer that contains the subject depth and then the background
    /// depth, in metres, after the recorded commands have run.
    pub(crate) const fn result(&self) -> vk::Buffer {
        self.result.buffer
    }

    /// Records the selection. The caller adds a barrier before reading
    /// [`SubjectDepths::result`].
    pub(crate) fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let between = |src: vk::AccessFlags, src_stage: vk::PipelineStageFlags| {
            let barriers = [vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            // SAFETY: the command buffer is recording.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    src_stage,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barriers,
                    &[],
                    &[],
                );
            }
        };
        let after_shader = || {
            between(
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
        };
        let wide = [self.groups, 1, 1];
        let single = [1, 1, 1];

        // SAFETY: the command buffer is recording, and the state buffer was
        // created with TRANSFER_DST.
        unsafe {
            device.cmd_fill_buffer(command_buffer, self.state.buffer, 0, vk::WHOLE_SIZE, 0);
        }
        between(
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
        );
        self.count
            .record_dispatch(device, command_buffer, &self.descriptors, wide);
        after_shader();
        self.setup
            .record_dispatch(device, command_buffer, &self.descriptors, single);
        after_shader();
        for _ in 0..ROUNDS {
            self.histogram
                .record_dispatch(device, command_buffer, &self.descriptors, wide);
            after_shader();
            self.select
                .record_dispatch(device, command_buffer, &self.descriptors, single);
            after_shader();
        }
        self.finish
            .record_dispatch(device, command_buffer, &self.descriptors, single);
    }

    fn values(&self) -> (f32, f32) {
        match self.result.floats() {
            [subject, background, ..] => (*subject, *background),
            _ => (0.0, 0.0),
        }
    }
}

/// The shaders' `Region` uniform: the size, then the centre region from a
/// quarter to three quarters of each axis, as `auto_subject_depth_meters`
/// takes it.
fn region_bytes(dimensions: Dimensions) -> Vec<u8> {
    let (width, height) = (dimensions.width(), dimensions.height());
    let x0 = width / 4;
    let x1 = (width * 3 / 4).max(x0 + 1).min(width);
    let y0 = height / 4;
    let y1 = (height * 3 / 4).max(y0 + 1).min(height);
    [width, height, x0, x1, y0, y1]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// Finds the subject and background depths of a depth map on the GPU, as
/// `auto_subject_depth_meters` in `dp2-core` does. The effect passes record
/// the same work in their own submissions; this pass runs it alone.
pub struct SubjectDepthPass {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    depths: SubjectDepths,
    depth: HostBuffer,
    len: usize,
}

impl SubjectDepthPass {
    /// Builds the pass for depth maps of `dimensions`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if the device cannot create the buffers or
    /// pipelines.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{GpuContext, SubjectDepthPass};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = SubjectDepthPass::new(&context, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(context: &Arc<GpuContext>, dimensions: Dimensions) -> Result<Self, GpuError> {
        let len = dimensions.pixel_count();
        let depth = HostBuffer::new(
            context,
            len * size_of::<f32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let depths = SubjectDepths::new(context, dimensions, depth.buffer)?;
        let submission = Submission::record(context, |device, command_buffer| {
            depths.record(device, command_buffer);
            let to_host = [buffer_barrier(
                depths.result(),
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::HOST_READ,
            )];
            // SAFETY: the command buffer is recording, and the result buffer
            // lives as long as the pass.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &to_host,
                    &[],
                );
            }
        })?;
        Ok(Self {
            submission,
            depths,
            depth,
            len,
        })
    }

    /// Returns the subject depth and the background depth of `depth`, a
    /// depth map in metres in row-major order.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongDepthLength`] if `depth` does not have one
    /// value for each pixel that the pass was built for, and
    /// [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{GpuContext, SubjectDepthPass};
    ///
    /// let context = GpuContext::new()?;
    /// let mut pass = SubjectDepthPass::new(&context, Dimensions::new(2, 1)?)?;
    /// let (subject, background) = pass.run(&[1.0, 4.0])?;
    /// assert!(subject <= background);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(&mut self, depth: &[f32]) -> Result<(f32, f32), GpuError> {
        if depth.len() != self.len {
            return Err(GpuError::WrongDepthLength {
                expected: self.len,
                actual: depth.len(),
            });
        }
        let bytes: Vec<u8> = depth.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.depth.write(0, &bytes);
        self.submission.run()?;
        Ok(self.depths.values())
    }
}
