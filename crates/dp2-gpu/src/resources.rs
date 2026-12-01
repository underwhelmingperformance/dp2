// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::{ptr::NonNull, sync::Arc};

use ash::vk;

use crate::{GpuContext, GpuError, MemoryPurpose, context::VulkanDevice};

/// A buffer in host-visible, coherent memory that stays mapped.
pub(crate) struct HostBuffer {
    context: Arc<GpuContext>,
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
    mapped: NonNull<u8>,
}

impl HostBuffer {
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        size: usize,
        usage: vk::BufferUsageFlags,
        purpose: MemoryPurpose,
    ) -> Result<Self, GpuError> {
        let device = context.device();
        let info = vk::BufferCreateInfo::default()
            .size(size as vk::DeviceSize)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the create info outlives the call.
        let buffer = unsafe { device.create_buffer(&info, None)? };
        // SAFETY: `buffer` was created from this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // The CPU reads readback buffers. Uncached memory, which drivers often
        // list first, makes those reads many times slower.
        let cached = (purpose == MemoryPurpose::Readback)
            .then(|| {
                context
                    .memory_type(
                        requirements,
                        coherent | vk::MemoryPropertyFlags::HOST_CACHED,
                        purpose,
                    )
                    .ok()
            })
            .flatten();
        let allocated = cached
            .map_or_else(|| context.memory_type(requirements, coherent, purpose), Ok)
            .and_then(|memory_type| allocate(context, requirements, memory_type));
        let memory = match allocated {
            Ok(memory) => memory,
            Err(err) => {
                // SAFETY: nothing uses the buffer yet.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        // SAFETY: the memory is host-visible, unmapped, and at least
        // `requirements.size` bytes long. Binding at offset 0 meets the
        // buffer's alignment.
        let mapped = unsafe {
            device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            })
        };
        let mapped = mapped.and_then(|pointer| {
            NonNull::new(pointer.cast::<u8>()).ok_or(vk::Result::ERROR_MEMORY_MAP_FAILED)
        });
        match mapped {
            Ok(mapped) => Ok(Self {
                context: Arc::clone(context),
                buffer,
                memory,
                size,
                mapped,
            }),
            Err(err) => {
                // SAFETY: nothing uses the buffer or the memory yet.
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                }
                Err(err.into())
            }
        }
    }

    /// Copies `bytes` into the buffer at `offset`.
    ///
    /// # Panics
    ///
    /// Panics if the bytes do not fit, which would be a bug in the pass.
    pub(crate) fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset + bytes.len() <= self.size,
            "write past the end of a host buffer"
        );
        // SAFETY: the mapping covers `size` bytes, the range is inside it,
        // and the GPU does not use the buffer between submissions.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.mapped.as_ptr().add(offset),
                bytes.len(),
            );
        }
    }

    /// The device that the buffer belongs to.
    pub(crate) const fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    /// The buffer's contents.
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping covers `size` bytes. The GPU does not write to
        // the buffer while `&self` is borrowed, because a submission needs
        // `&mut` and waits for its fence.
        unsafe { std::slice::from_raw_parts(self.mapped.as_ptr(), self.size) }
    }

    /// The buffer's contents as `f32` values.
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "Vulkan aligns a mapping to minMemoryMapAlignment, which is at least 64 bytes"
    )]
    pub(crate) fn floats(&self) -> &[f32] {
        // SAFETY: the mapping covers `size` bytes and is aligned to at least
        // `minMemoryMapAlignment`, which Vulkan requires to be 64 or more.
        // The GPU does not write to the buffer while `&self` is borrowed,
        // because a submission needs `&mut` and waits for its fence.
        unsafe {
            std::slice::from_raw_parts(
                self.mapped.as_ptr().cast::<f32>(),
                self.size / size_of::<f32>(),
            )
        }
    }
}

// SAFETY: a Vulkan mapping is not tied to the thread that created it, and
// every access to the mapped memory goes through `&self` or `&mut self`.
unsafe impl Send for HostBuffer {}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        let device = self.context.device();
        // SAFETY: the pass that owns the buffer waits for the GPU before it
        // drops its fields.
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// A single-plane 2D image that compute shaders sample, in device-local
/// memory when the device has it.
pub(crate) struct DeviceImage {
    context: Arc<GpuContext>,
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    memory: vk::DeviceMemory,
}

impl DeviceImage {
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self, GpuError> {
        let device = context.device();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent.into())
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the create info outlives the call.
        let image = unsafe { device.create_image(&info, None)? };
        // SAFETY: `image` was created from this device.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let memory_type = context
            .memory_type(
                requirements,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                MemoryPurpose::Image,
            )
            .or_else(|_| {
                context.memory_type(
                    requirements,
                    vk::MemoryPropertyFlags::empty(),
                    MemoryPurpose::Image,
                )
            });
        let memory = match memory_type
            .and_then(|memory_type| allocate(context, requirements, memory_type))
        {
            Ok(memory) => memory,
            Err(err) => {
                // SAFETY: nothing uses the image yet.
                unsafe { device.destroy_image(image, None) };
                return Err(err);
            }
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(COLOR);
        // SAFETY: the memory is large enough for the image, and the view
        // describes the image's only mip level and layer.
        let view = unsafe {
            device
                .bind_image_memory(image, memory, 0)
                .and_then(|()| device.create_image_view(&view_info, None))
        };
        match view {
            Ok(view) => Ok(Self {
                context: Arc::clone(context),
                image,
                view,
                memory,
            }),
            Err(err) => {
                // SAFETY: nothing uses the image or the memory yet.
                unsafe {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                Err(err.into())
            }
        }
    }
}

impl Drop for DeviceImage {
    fn drop(&mut self) {
        let device = self.context.device();
        // SAFETY: the pass that owns the image waits for the GPU before it
        // drops its fields.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// A Vulkan object that the device destroys with one call.
pub(crate) trait DeviceObject: Copy {
    /// Destroys the object.
    ///
    /// # Safety
    ///
    /// The GPU must have finished every submission that uses the object.
    unsafe fn destroy(self, device: &ash::Device);
}

macro_rules! device_object {
    ($($handle:ty => $destroy:ident),* $(,)?) => {
        $(impl DeviceObject for $handle {
            unsafe fn destroy(self, device: &ash::Device) {
                // SAFETY: the caller guarantees that the GPU no longer uses
                // the object.
                unsafe { device.$destroy(self, None) }
            }
        })*
    };
}

device_object!(
    vk::DescriptorSetLayout => destroy_descriptor_set_layout,
    vk::DescriptorPool => destroy_descriptor_pool,
    vk::PipelineLayout => destroy_pipeline_layout,
    vk::ShaderModule => destroy_shader_module,
    vk::Pipeline => destroy_pipeline,
    vk::CommandPool => destroy_command_pool,
    vk::Fence => destroy_fence,
);

/// A device object that is destroyed when its owner is dropped.
pub(crate) struct Owned<T: DeviceObject> {
    device: Arc<VulkanDevice>,
    handle: T,
}

impl<T: DeviceObject> Owned<T> {
    pub(crate) fn new(context: &Arc<GpuContext>, handle: T) -> Self {
        Self {
            device: Arc::clone(context.device_owner()),
            handle,
        }
    }

    pub(crate) const fn get(&self) -> T {
        self.handle
    }
}

impl<T: DeviceObject> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: the pass that owns the object waits for the GPU before it
        // drops its fields.
        unsafe { self.handle.destroy(&self.device.handle) };
    }
}

/// The colour aspect of an image's only mip level and layer.
pub(crate) const COLOR: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

fn allocate(
    context: &Arc<GpuContext>,
    requirements: vk::MemoryRequirements,
    memory_type: u32,
) -> Result<vk::DeviceMemory, GpuError> {
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(memory_type);
    // SAFETY: the allocate info outlives the call, and `memory_type` is a
    // valid index for this device.
    Ok(unsafe { context.device().allocate_memory(&info, None)? })
}
