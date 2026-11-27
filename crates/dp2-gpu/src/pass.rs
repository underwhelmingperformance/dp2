// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The parts that every compute pass has: a descriptor set, compute
//! pipelines, and a command buffer that is recorded once and submitted for
//! each frame.

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::{
    any::Any,
    io::Cursor,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use ash::vk;

use crate::{GpuContext, GpuError, resources::Owned};

/// What a binding of a pass's descriptor set refers to.
pub(crate) enum Binding {
    /// An image that the shader reads with `textureLoad`.
    SampledImage(vk::ImageView),
    /// A storage buffer.
    Storage(vk::Buffer),
    /// A uniform buffer.
    Uniform(vk::Buffer),
}

impl Binding {
    const fn kind(&self) -> vk::DescriptorType {
        match self {
            Self::SampledImage(_) => vk::DescriptorType::SAMPLED_IMAGE,
            Self::Storage(_) => vk::DescriptorType::STORAGE_BUFFER,
            Self::Uniform(_) => vk::DescriptorType::UNIFORM_BUFFER,
        }
    }
}

/// One descriptor set whose bindings are numbered from 0, in the order that
/// [`DescriptorSet::new`] receives them.
pub(crate) struct DescriptorSet {
    set_layout: Owned<vk::DescriptorSetLayout>,
    _pool: Owned<vk::DescriptorPool>,
    set: vk::DescriptorSet,
}

impl DescriptorSet {
    pub(crate) fn new(context: &Arc<GpuContext>, bindings: &[Binding]) -> Result<Self, GpuError> {
        let device = context.device();
        let layout_bindings: Vec<_> = bindings
            .iter()
            .zip(0..)
            .map(|(binding, index)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index)
                    .descriptor_type(binding.kind())
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        // SAFETY: the create info outlives the call.
        let set_layout = Owned::new(context, unsafe {
            device.create_descriptor_set_layout(&layout_info, None)?
        });
        let pool_sizes: Vec<_> = bindings
            .iter()
            .map(|binding| vk::DescriptorPoolSize {
                ty: binding.kind(),
                descriptor_count: 1,
            })
            .collect();
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: the create info outlives the call.
        let pool = Owned::new(context, unsafe {
            device.create_descriptor_pool(&pool_info, None)?
        });
        let set_layouts = [set_layout.get()];
        let set_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool.get())
            .set_layouts(&set_layouts);
        // SAFETY: the pool has room for exactly this set.
        let set = unsafe { device.allocate_descriptor_sets(&set_info)? }[0];

        let images: Vec<_> = bindings
            .iter()
            .map(|binding| match binding {
                Binding::SampledImage(view) => [vk::DescriptorImageInfo::default()
                    .image_view(*view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                Binding::Storage(_) | Binding::Uniform(_) => [vk::DescriptorImageInfo::default()],
            })
            .collect();
        let buffers: Vec<_> = bindings
            .iter()
            .map(|binding| match binding {
                Binding::Storage(buffer) | Binding::Uniform(buffer) => {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(*buffer)
                        .range(vk::WHOLE_SIZE)]
                }
                Binding::SampledImage(_) => [vk::DescriptorBufferInfo::default()],
            })
            .collect();
        let writes: Vec<_> = bindings
            .iter()
            .zip(images.iter().zip(&buffers))
            .zip(0..)
            .map(|((binding, (image, buffer)), index)| {
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(index)
                    .descriptor_type(binding.kind());
                match binding {
                    Binding::SampledImage(_) => write.image_info(image),
                    Binding::Storage(_) | Binding::Uniform(_) => write.buffer_info(buffer),
                }
            })
            .collect();
        // SAFETY: every write refers to a live view or buffer of the type
        // that its binding declares.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(Self {
            set_layout,
            _pool: pool,
            set,
        })
    }

    pub(crate) const fn set(&self) -> vk::DescriptorSet {
        self.set
    }

    /// Points storage binding `index` at `buffer`.
    ///
    /// # Safety
    ///
    /// No submission that uses the set may be pending, and `buffer` must be
    /// a live storage buffer of the set's device.
    pub(crate) unsafe fn set_storage(&self, device: &ash::Device, index: u32, buffer: vk::Buffer) {
        let buffers = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(vk::WHOLE_SIZE)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(index)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buffers)];
        // SAFETY: the caller guarantees that the set is idle and the buffer
        // is live.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

/// A compute pipeline for a shader whose entry point is `main`. Every
/// pipeline of a pass uses the pass's descriptor set.
pub(crate) struct Pipeline {
    // Fields drop in this order.
    handle: Owned<vk::Pipeline>,
    _shader: Owned<vk::ShaderModule>,
    layout: Owned<vk::PipelineLayout>,
}

impl Pipeline {
    /// Builds a pipeline from `spirv`, which build.rs compiled and validated.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        descriptors: &DescriptorSet,
        spirv: &[u8],
    ) -> Result<Self, GpuError> {
        let device = context.device();
        let set_layouts = [descriptors.set_layout.get()];
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: the create info outlives the call.
        let layout = Owned::new(context, unsafe {
            device.create_pipeline_layout(&layout_info, None)?
        });
        let code = ash::util::read_spv(&mut Cursor::new(spirv)).map_err(GpuError::Shader)?;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: build.rs validated the module before writing it.
        let shader = Owned::new(context, unsafe {
            device.create_shader_module(&shader_info, None)?
        });
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader.get())
            .name(c"main");
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.get())];
        // SAFETY: the shader's bindings are a subset of the descriptor set's.
        let pipelines = unsafe {
            device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
                .map_err(|(_, err)| err)?
        };
        Ok(Self {
            handle: Owned::new(context, pipelines[0]),
            _shader: shader,
            layout,
        })
    }

    /// Records binding this pipeline and `descriptors` and dispatching
    /// `groups` workgroups.
    pub(crate) fn record_dispatch(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        descriptors: &DescriptorSet,
        groups: [u32; 3],
    ) {
        // SAFETY: the command buffer is recording, and the pipeline and the
        // set live as long as the pass.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.handle.get(),
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.layout.get(),
                0,
                &[descriptors.set()],
                &[],
            );
            device.cmd_dispatch(command_buffer, groups[0], groups[1], groups[2]);
        }
    }
}

/// The fence of one submission, shared by the frames that the submission
/// writes. It keeps the objects passed to [`SubmissionFence::keep`] until the
/// submission has finished: dropping the last reference waits for the
/// submission before it releases them.
pub(crate) struct SubmissionFence {
    context: Arc<GpuContext>,
    fence: vk::Fence,
    submitted: bool,
    kept: Mutex<Vec<Box<dyn Any + Send + Sync>>>,
}

impl SubmissionFence {
    fn new(context: &Arc<GpuContext>) -> Result<Self, GpuError> {
        // SAFETY: the create info outlives the call.
        let fence = unsafe {
            context
                .device()
                .create_fence(&vk::FenceCreateInfo::default(), None)?
        };
        Ok(Self {
            context: Arc::clone(context),
            fence,
            submitted: false,
            kept: Mutex::new(Vec::new()),
        })
    }

    /// Waits for the submission for at most `timeout`, and returns whether it
    /// has finished.
    pub(crate) fn wait(&self, timeout: Duration) -> Result<bool, GpuError> {
        let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: the fence belongs to this device and has been submitted.
        let waited = unsafe {
            self.context
                .device()
                .wait_for_fences(&[self.fence], true, nanos)
        };
        match waited {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(err) => Err(err.into()),
        }
    }

    /// Keeps `object`, such as a frame that the submission reads, until the
    /// submission has finished.
    pub(crate) fn keep(&self, object: impl Any + Send + Sync) {
        self.kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Box::new(object));
    }
}

impl Drop for SubmissionFence {
    fn drop(&mut self) {
        if self.submitted && !self.wait(Duration::from_secs(1)).unwrap_or(false) {
            tracing::warn!(
                "a GPU submission did not finish within a second; waiting for the device"
            );
            let _ = self.context.wait_idle();
        }
        // SAFETY: the submission has finished, so the GPU no longer uses the
        // fence.
        unsafe { self.context.device().destroy_fence(self.fence, None) };
    }
}

/// A command buffer that a pass submits for each frame. Most passes record it
/// once. A pass whose buffers change from frame to frame records it again
/// before each submission.
///
/// [`Submission::run`] waits for the submission to finish.
/// [`Submission::record_and_submit`] returns without waiting, and the next use
/// of the command buffer waits for the previous submission instead.
pub(crate) struct Submission {
    context: Arc<GpuContext>,
    command_buffer: vk::CommandBuffer,
    previous: Option<Arc<SubmissionFence>>,
    running: bool,
    // Fields drop in this order. The pool frees the command buffer.
    fence: Owned<vk::Fence>,
    pool: Owned<vk::CommandPool>,
}

impl Submission {
    /// Allocates the command buffer and calls `record` to fill it.
    pub(crate) fn record(
        context: &Arc<GpuContext>,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<Self, GpuError> {
        let device = context.device();
        let pool_info =
            vk::CommandPoolCreateInfo::default().queue_family_index(context.queue_family());
        // SAFETY: the create info outlives the call.
        let pool = Owned::new(context, unsafe {
            device.create_command_pool(&pool_info, None)?
        });
        let buffer_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool.get())
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the allocate info outlives the call.
        let command_buffer = unsafe { device.allocate_command_buffers(&buffer_info)? }[0];
        // SAFETY: the command buffer is new, so nothing is using it.
        unsafe {
            device.begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())?;
        }
        record(device, command_buffer);
        // SAFETY: recording began above.
        unsafe { device.end_command_buffer(command_buffer)? };
        // SAFETY: the create info outlives the call.
        let fence = Owned::new(context, unsafe {
            device.create_fence(&vk::FenceCreateInfo::default(), None)?
        });
        Ok(Self {
            context: Arc::clone(context),
            command_buffer,
            previous: None,
            running: false,
            fence,
            pool,
        })
    }

    /// Waits for the previous submission of the command buffer to finish, so
    /// the pass can write the buffers that the submission reads.
    pub(crate) fn wait_for_previous(&mut self) -> Result<(), GpuError> {
        if let Some(previous) = &self.previous {
            previous.wait(Duration::MAX)?;
        }
        self.previous = None;
        Ok(())
    }

    /// Records the command buffer again with `record`, then submits it and
    /// waits for it to finish.
    pub(crate) fn record_and_run(
        &mut self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), GpuError> {
        self.rerecord(record)?;
        self.run()
    }

    /// Records the command buffer again with `record` and submits it, and
    /// returns the submission's fence without waiting for it.
    pub(crate) fn record_and_submit(
        &mut self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<Arc<SubmissionFence>, GpuError> {
        self.rerecord(record)?;
        let mut fence = SubmissionFence::new(&self.context)?;
        let command_buffers = [self.command_buffer];
        let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        // SAFETY: the command buffer refers only to objects of its pass, which
        // the pass keeps until it waits for this submission, and the fence is
        // new.
        unsafe { self.context.submit(&submit, fence.fence)? };
        fence.submitted = true;
        let fence = Arc::new(fence);
        self.previous = Some(Arc::clone(&fence));
        Ok(fence)
    }

    /// Waits for the previous submission, then records the command buffer
    /// again with `record`.
    fn rerecord(
        &mut self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), GpuError> {
        self.wait_for_previous()?;
        let device = self.context.device();
        // SAFETY: the previous submission has finished, so resetting the pool
        // releases nothing that the GPU uses.
        unsafe {
            device.reset_command_pool(self.pool.get(), vk::CommandPoolResetFlags::empty())?;
            device.begin_command_buffer(
                self.command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        record(device, self.command_buffer);
        // SAFETY: recording began above.
        unsafe { device.end_command_buffer(self.command_buffer)? };
        Ok(())
    }

    /// Submits the command buffer and waits for it to finish.
    pub(crate) fn run(&mut self) -> Result<(), GpuError> {
        self.wait_for_previous()?;
        let device = self.context.device();
        let fences = [self.fence.get()];
        let command_buffers = [self.command_buffer];
        let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        self.running = true;
        // SAFETY: the command buffer refers only to objects of its pass, the
        // previous submission's fence has been waited for and reset, and
        // `&mut self` keeps other submissions of this command buffer out.
        unsafe {
            self.context.submit(&submit, self.fence.get())?;
            device.wait_for_fences(&fences, true, u64::MAX)?;
            device.reset_fences(&fences)?;
        }
        self.running = false;
        Ok(())
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        // `run` can fail after submitting. Waiting here keeps the GPU from
        // using the objects that the pass destroys after this.
        if self.running || self.previous.is_some() {
            let _ = self.context.wait_idle();
        }
    }
}

/// A barrier from `src` work to `dst` work on the whole of `buffer`.
pub(crate) fn buffer_barrier(
    buffer: vk::Buffer,
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .src_access_mask(src)
        .dst_access_mask(dst)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .size(vk::WHOLE_SIZE)
}
