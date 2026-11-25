// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::io::Cursor;

use ash::vk;
use dp2_core::Dimensions;

use crate::{
    GpuContext, GpuError, MemoryPurpose, Nv12Frame,
    nv12::{chroma_dimensions, chroma_len, luma_len},
    resources::{COLOR, DeviceImage, HostBuffer, Owned},
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/preprocess.spv"));
const WORKGROUP: u32 = 8;

/// Converts NV12 frames to the depth model's input tensor on the GPU: planar
/// RGB (NCHW) in `[0, 1]`, resized with bilinear interpolation. It produces
/// the same tensor as the CPU path in `dp2-depth`, apart from float rounding.
///
/// The pass is built for one input size and one tensor size. The tensor
/// stays in host-visible memory, so ONNX Runtime can read it as a CPU tensor.
pub struct Preprocessor<'context> {
    context: &'context GpuContext,
    input: Dimensions,
    chroma_offset: usize,
    command_buffer: vk::CommandBuffer,
    // Fields drop in this order. The command pool frees the command buffer.
    fence: Owned<'context, vk::Fence>,
    _commands: Owned<'context, vk::CommandPool>,
    _pipeline: Owned<'context, vk::Pipeline>,
    _shader: Owned<'context, vk::ShaderModule>,
    _layout: Owned<'context, vk::PipelineLayout>,
    _pool: Owned<'context, vk::DescriptorPool>,
    _set_layout: Owned<'context, vk::DescriptorSetLayout>,
    _luma: DeviceImage<'context>,
    _chroma: DeviceImage<'context>,
    upload: HostBuffer<'context>,
    _sizes: HostBuffer<'context>,
    tensor: HostBuffer<'context>,
}

impl<'context> Preprocessor<'context> {
    /// Builds the pass for frames of `input` and a tensor of `target`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if the device cannot create the buffers, images
    /// or pipeline.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let input = Dimensions::new(1280, 720)?;
    /// let _pass = Preprocessor::new(&context, input, Dimensions::new(512, 512)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &'context GpuContext,
        input: Dimensions,
        target: Dimensions,
    ) -> Result<Self, GpuError> {
        let chroma_offset = luma_len(input).next_multiple_of(4);
        let tensor_len = target.width() as usize * target.height() as usize * 3;
        let upload = HostBuffer::new(
            context,
            chroma_offset + chroma_len(input),
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryPurpose::Upload,
        )?;
        let mut sizes = HostBuffer::new(
            context,
            4 * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let tensor = HostBuffer::new(
            context,
            tensor_len * size_of::<f32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?;
        let size_words = [
            input.width(),
            input.height(),
            target.width(),
            target.height(),
        ];
        let size_bytes: Vec<u8> = size_words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        sizes.write(0, &size_bytes);

        let (chroma_width, chroma_height) = chroma_dimensions(input);
        let luma = DeviceImage::new(
            context,
            vk::Format::R8_UNORM,
            extent(input.width(), input.height()),
        )?;
        let chroma = DeviceImage::new(
            context,
            vk::Format::R8G8_UNORM,
            extent(chroma_width, chroma_height),
        )?;

        let descriptors = Descriptors::new(context, [&luma, &chroma], &tensor, &sizes)?;
        let compute = Compute::new(context, &descriptors.set_layout)?;
        let commands = command_pool(context)?;
        let command_buffer = allocate_command_buffer(context, &commands)?;
        let recording = Recording {
            upload: upload.buffer,
            chroma_offset,
            luma: luma.image,
            chroma: chroma.image,
            tensor: tensor.buffer,
            pipeline: compute.pipeline.get(),
            layout: compute.layout.get(),
            set: descriptors.set,
            input,
            target,
        };
        recording.record(context.device(), command_buffer)?;
        // SAFETY: the create info outlives the call.
        let fence = unsafe {
            context
                .device()
                .create_fence(&vk::FenceCreateInfo::default(), None)?
        };

        Ok(Self {
            context,
            input,
            chroma_offset,
            command_buffer,
            fence: Owned::new(context, fence),
            _commands: commands,
            _pipeline: compute.pipeline,
            _shader: compute.shader,
            _layout: compute.layout,
            _pool: descriptors.pool,
            _set_layout: descriptors.set_layout,
            _luma: luma,
            _chroma: chroma,
            upload,
            _sizes: sizes,
            tensor,
        })
    }

    /// Converts `frame` and returns the tensor: three planes of `target`
    /// size, red, then green, then blue.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongDimensions`] if `frame` is not the size that
    /// the pass was built for, and [`GpuError::Vulkan`] if the submission
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{GpuContext, Nv12Frame, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(2, 2)?;
    /// let mut pass = Preprocessor::new(&context, size, size)?;
    /// let tensor = pass.run(&Nv12Frame::new(size, &[235, 235, 235, 235, 128, 128])?)?;
    /// assert_eq!(tensor.len(), 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(&mut self, frame: &Nv12Frame<'_>) -> Result<&[f32], GpuError> {
        if frame.dimensions() != self.input {
            return Err(GpuError::WrongDimensions {
                expected: self.input,
                actual: frame.dimensions(),
            });
        }
        self.upload.write(0, frame.luma());
        self.upload.write(self.chroma_offset, frame.chroma());

        let device = self.context.device();
        let fences = [self.fence.get()];
        let command_buffers = [self.command_buffer];
        let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        // SAFETY: the command buffer was recorded for this pass's objects,
        // the previous submission's fence has been waited for and reset, and
        // `&mut self` keeps other submissions of this pass out.
        unsafe {
            device.queue_submit(self.context.queue(), &submit, self.fence.get())?;
            device.wait_for_fences(&fences, true, u64::MAX)?;
            device.reset_fences(&fences)?;
        }
        Ok(self.tensor.floats())
    }
}

impl Drop for Preprocessor<'_> {
    fn drop(&mut self) {
        // `run` can fail after submitting. Waiting here keeps the GPU from
        // using the objects that the fields destroy.
        // SAFETY: the queue belongs to the context, which outlives the pass.
        let _ = unsafe { self.context.device().queue_wait_idle(self.context.queue()) };
    }
}

fn extent(width: u32, height: u32) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

/// The descriptor set that binds the planes, the tensor and the sizes.
struct Descriptors<'context> {
    set_layout: Owned<'context, vk::DescriptorSetLayout>,
    pool: Owned<'context, vk::DescriptorPool>,
    set: vk::DescriptorSet,
}

impl<'context> Descriptors<'context> {
    fn new(
        context: &'context GpuContext,
        planes: [&DeviceImage<'_>; 2],
        tensor: &HostBuffer<'_>,
        sizes: &HostBuffer<'_>,
    ) -> Result<Self, GpuError> {
        let device = context.device();
        let bindings = [
            binding(0, vk::DescriptorType::SAMPLED_IMAGE),
            binding(1, vk::DescriptorType::SAMPLED_IMAGE),
            binding(2, vk::DescriptorType::STORAGE_BUFFER),
            binding(3, vk::DescriptorType::UNIFORM_BUFFER),
        ];
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: the create info outlives the call.
        let set_layout = Owned::new(context, unsafe {
            device.create_descriptor_set_layout(&layout_info, None)?
        });
        let pool_sizes = [
            pool_size(vk::DescriptorType::SAMPLED_IMAGE, 2),
            pool_size(vk::DescriptorType::STORAGE_BUFFER, 1),
            pool_size(vk::DescriptorType::UNIFORM_BUFFER, 1),
        ];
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

        let image = |image: &DeviceImage<'_>| {
            [vk::DescriptorImageInfo::default()
                .image_view(image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        };
        let buffer = |buffer: &HostBuffer<'_>| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffer.buffer)
                .range(vk::WHOLE_SIZE)]
        };
        let (luma, chroma) = (image(planes[0]), image(planes[1]));
        let (tensor, sizes) = (buffer(tensor), buffer(sizes));
        let write = |binding, kind| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(kind)
        };
        let writes = [
            write(0, vk::DescriptorType::SAMPLED_IMAGE).image_info(&luma),
            write(1, vk::DescriptorType::SAMPLED_IMAGE).image_info(&chroma),
            write(2, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&tensor),
            write(3, vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&sizes),
        ];
        // SAFETY: every write refers to a live view or buffer of the type
        // that its binding declares.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(Self {
            set_layout,
            pool,
            set,
        })
    }
}

/// The compute pipeline and the objects that it is built from.
struct Compute<'context> {
    layout: Owned<'context, vk::PipelineLayout>,
    shader: Owned<'context, vk::ShaderModule>,
    pipeline: Owned<'context, vk::Pipeline>,
}

impl<'context> Compute<'context> {
    fn new(
        context: &'context GpuContext,
        set_layout: &Owned<'_, vk::DescriptorSetLayout>,
    ) -> Result<Self, GpuError> {
        let device = context.device();
        let set_layouts = [set_layout.get()];
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: the create info outlives the call.
        let layout = Owned::new(context, unsafe {
            device.create_pipeline_layout(&layout_info, None)?
        });
        let code = ash::util::read_spv(&mut Cursor::new(SHADER)).map_err(GpuError::Shader)?;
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
        // SAFETY: the shader's bindings match the pipeline layout.
        let pipelines = unsafe {
            device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
                .map_err(|(_, err)| err)?
        };
        Ok(Self {
            layout,
            shader,
            pipeline: Owned::new(context, pipelines[0]),
        })
    }
}

fn command_pool(context: &GpuContext) -> Result<Owned<'_, vk::CommandPool>, GpuError> {
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(context.queue_family());
    // SAFETY: the create info outlives the call.
    Ok(Owned::new(context, unsafe {
        context.device().create_command_pool(&info, None)?
    }))
}

fn allocate_command_buffer(
    context: &GpuContext,
    pool: &Owned<'_, vk::CommandPool>,
) -> Result<vk::CommandBuffer, GpuError> {
    let info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool.get())
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the allocate info outlives the call.
    Ok(unsafe { context.device().allocate_command_buffers(&info)? }[0])
}

/// The objects that the pass's command buffer refers to.
struct Recording {
    upload: vk::Buffer,
    chroma_offset: usize,
    luma: vk::Image,
    chroma: vk::Image,
    tensor: vk::Buffer,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    input: Dimensions,
    target: Dimensions,
}

impl Recording {
    fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
    ) -> Result<(), GpuError> {
        // SAFETY: the command buffer is new, so nothing is using it.
        unsafe {
            device.begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())?;
        }
        self.record_upload(device, command_buffer);
        self.record_dispatch(device, command_buffer);
        // SAFETY: recording began above.
        unsafe { device.end_command_buffer(command_buffer)? };
        Ok(())
    }

    /// Copies the planes from the upload buffer into the images and makes
    /// them readable by the shader.
    fn record_upload(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let planes = [self.luma, self.chroma];
        let to_transfer = planes.map(|image| {
            image_barrier(
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        });
        let to_shader = planes.map(|image| {
            image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
        });
        let (chroma_width, chroma_height) = chroma_dimensions(self.input);
        let luma_copy = plane_copy(0, self.input.width(), self.input.height());
        let chroma_copy = plane_copy(self.chroma_offset, chroma_width, chroma_height);

        // SAFETY: the command buffer is recording, and every object here
        // lives as long as the pass.
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_transfer,
            );
            device.cmd_copy_buffer_to_image(
                command_buffer,
                self.upload,
                self.luma,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &luma_copy,
            );
            device.cmd_copy_buffer_to_image(
                command_buffer,
                self.upload,
                self.chroma,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &chroma_copy,
            );
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_shader,
            );
        }
    }

    /// Runs the shader over the tensor and makes the tensor readable by the
    /// host.
    fn record_dispatch(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let to_host = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.tensor)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: the command buffer is recording, and every object here
        // lives as long as the pass.
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            device.cmd_dispatch(
                command_buffer,
                self.target.width().div_ceil(WORKGROUP),
                self.target.height().div_ceil(WORKGROUP),
                1,
            );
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
    }
}

fn plane_copy(offset: usize, width: u32, height: u32) -> [vk::BufferImageCopy; 1] {
    [vk::BufferImageCopy::default()
        .buffer_offset(offset as vk::DeviceSize)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })]
}

fn binding(index: u32, kind: vk::DescriptorType) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(index)
        .descriptor_type(kind)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn pool_size(kind: vk::DescriptorType, count: u32) -> vk::DescriptorPoolSize {
    vk::DescriptorPoolSize {
        ty: kind,
        descriptor_count: count,
    }
}

fn image_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(COLOR)
}
