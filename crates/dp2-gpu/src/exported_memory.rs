// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "Vulkan calls are unsafe; each block states what it relies on"
)]

use std::{
    ffi::c_void,
    os::fd::{AsFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::NonNull,
    sync::{Arc, Mutex, OnceLock},
};

use ash::vk;

use crate::{
    GpuContext, GpuError, GpuWork, MemoryPurpose, context::exported_buffer_usage,
    output_memory::OutputState,
};

/// A host-visible GPU buffer whose memory is exported as a linear DMA-BUF,
/// which a consumer imports or maps, so the GPU's writes reach the consumer
/// without a copy, as `docs/gpu-output-buffers.md` describes.
pub struct ExportedMemory {
    context: Arc<GpuContext>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapping: NonNull<c_void>,
    size: usize,
    dma_buf: OwnedFd,
    pub(crate) output: OnceLock<Arc<Mutex<OutputState>>>,
}

// SAFETY: the mapping lives as long as this value, and every method reads it
// or hands out the DMA-BUF; none writes it from the CPU.
unsafe impl Send for ExportedMemory {}
// SAFETY: as for `Send`.
unsafe impl Sync for ExportedMemory {}

impl ExportedMemory {
    /// Allocates at least `len` bytes and exports them as a DMA-BUF.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::NoDmaBufExport`] when the device cannot export a
    /// DMA-BUF, [`GpuError::NoMemoryType`] when it has no host-visible memory
    /// type for one, and [`GpuError::Vulkan`] when a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = ExportedMemory::new(&context, 640 * 480 * 4)?;
    /// assert!(memory.len() >= 640 * 480 * 4);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn new(context: &Arc<GpuContext>, len: usize) -> Result<Self, GpuError> {
        Self::allocate(context, len, false)
    }

    /// Allocates and exports memory as [`ExportedMemory::new`] does, in
    /// host-cached memory when the device has it. The CPU reads uncached
    /// memory, which drivers often list first, many times more slowly.
    pub(crate) fn for_host_reads(context: &Arc<GpuContext>, len: usize) -> Result<Self, GpuError> {
        Self::allocate(context, len, true)
    }

    fn allocate(context: &Arc<GpuContext>, len: usize, host_reads: bool) -> Result<Self, GpuError> {
        let export = context.dma_buf_export().ok_or(GpuError::NoDmaBufExport)?;
        let device = context.device();
        let handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut external_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        // A fill writes whole words, so the buffer covers whole words.
        let size = len.max(1).div_ceil(4) * 4;
        let info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(exported_buffer_usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external_info);
        // SAFETY: the create infos outlive the call.
        let buffer = unsafe { device.create_buffer(&info, None)? };
        let release_buffer = |err: GpuError| {
            // SAFETY: nothing uses the buffer yet.
            unsafe { device.destroy_buffer(buffer, None) };
            err
        };
        // SAFETY: `buffer` was created from this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let cached = host_reads
            .then(|| {
                context
                    .memory_type(
                        requirements,
                        coherent | vk::MemoryPropertyFlags::HOST_CACHED,
                        MemoryPurpose::DmaBufExport,
                    )
                    .ok()
            })
            .flatten();
        let memory_type = cached
            .map_or_else(
                || context.memory_type(requirements, coherent, MemoryPurpose::DmaBufExport),
                Ok,
            )
            .map_err(release_buffer)?;
        let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut dedicated)
            .push_next(&mut export_info);
        // SAFETY: the allocate infos outlive the call.
        let memory = unsafe { device.allocate_memory(&allocate, None) }
            .map_err(|err| release_buffer(err.into()))?;
        let release = |err: GpuError| {
            // SAFETY: nothing uses the memory yet.
            unsafe { device.free_memory(memory, None) };
            release_buffer(err)
        };
        // SAFETY: the memory was allocated for this buffer.
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|err| release(err.into()))?;
        // SAFETY: the memory is host-visible and not mapped yet.
        let mapping =
            unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(|err| release(err.into()))?;
        let mapping = NonNull::new(mapping).ok_or_else(|| release(GpuError::NoDmaBufExport))?;
        // The consumer can map the whole allocation, so clear it before the
        // export: new device memory may still contain another process's data.
        // SAFETY: the mapping covers the whole allocation, which is
        // host-coherent and not yet in use.
        unsafe {
            std::ptr::write_bytes(
                mapping.as_ptr().cast::<u8>(),
                0,
                usize::try_from(requirements.size).unwrap_or(0),
            );
        }
        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(handle_type);
        // SAFETY: the memory was allocated exportable as a DMA-BUF.
        let fd = unsafe { export.get_memory_fd(&fd_info) }.map_err(|err| {
            // SAFETY: nothing else refers to the mapping.
            unsafe { device.unmap_memory(memory) };
            release(err.into())
        })?;
        Ok(Self {
            context: Arc::clone(context),
            buffer,
            memory,
            mapping,
            size,
            // SAFETY: the export hands over a new file descriptor.
            dma_buf: unsafe { OwnedFd::from_raw_fd(fd) },
            output: OnceLock::new(),
        })
    }

    /// The DMA-BUF, which a consumer imports or maps.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::os::fd::AsRawFd;
    ///
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = ExportedMemory::new(&context, 4096)?;
    /// println!("DMA-BUF {}", memory.dma_buf().as_raw_fd());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub fn dma_buf(&self) -> BorrowedFd<'_> {
        self.dma_buf.as_fd()
    }

    /// The size of the buffer in bytes: the requested size rounded up to whole
    /// four-byte words. The DMA-BUF can be larger.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// assert!(ExportedMemory::new(&context, 100)?.len() >= 100);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.size
    }

    /// Whether the memory is empty, which it never is.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// assert!(!ExportedMemory::new(&context, 1)?.is_empty());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// The memory's contents. Read them only once the work that writes them
    /// has finished.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::time::Duration;
    ///
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = ExportedMemory::new(&context, 16)?;
    /// memory.fill(0)?.wait(Duration::from_secs(1))?;
    /// assert_eq!(memory.bytes()[0], 0);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping covers `size` bytes and lives as long as
        // `self`.
        unsafe { std::slice::from_raw_parts(self.mapping.as_ptr().cast::<u8>(), self.size) }
    }

    /// Fills the memory with copies of `value` on the GPU, as when a new
    /// output buffer is cleared, and returns the submitted work.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::NoFenceExport`] when the device cannot export
    /// fences, and [`GpuError::Vulkan`] when a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::time::Duration;
    ///
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = ExportedMemory::new(&context, 16)?;
    /// let work = memory.fill(0xff00_ff00)?;
    /// assert!(work.wait(Duration::from_secs(1))?);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn fill(&self, value: u32) -> Result<GpuWork, GpuError> {
        let buffer = self.buffer;
        GpuWork::submit(&self.context, |device, command_buffer| {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // SAFETY: the buffer is live, the command buffer is recording, and
            // the barrier makes the writes visible to the host once the work
            // has finished.
            unsafe {
                device.cmd_fill_buffer(command_buffer, buffer, 0, vk::WHOLE_SIZE, value);
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        })
    }

    /// The start of the host mapping of the memory.
    /// The memory as `f32` values, for a buffer that the GPU writes as
    /// floats.
    pub(crate) fn floats(&self) -> &[f32] {
        // SAFETY: the mapping covers `size` bytes, which `new` rounds up to
        // whole words, and Vulkan aligns a mapping to at least 64 bytes. The
        // GPU does not write the buffer while `&self` is borrowed, because
        // the pass that writes it needs `&mut` and waits for its fence.
        unsafe { std::slice::from_raw_parts(self.mapping.as_ptr().cast::<f32>(), self.size / 4) }
    }

    pub(crate) const fn mapping_ptr(&self) -> *mut u8 {
        self.mapping.as_ptr().cast::<u8>()
    }

    /// The device that allocated the memory.
    pub(crate) const fn context(&self) -> &Arc<GpuContext> {
        &self.context
    }

    /// The buffer that passes and copies write into.
    pub(crate) const fn buffer(&self) -> vk::Buffer {
        self.buffer
    }
}

impl Drop for ExportedMemory {
    fn drop(&mut self) {
        let device = self.context.device();
        // SAFETY: work that writes the memory keeps a reference to it until it
        // has finished, so the GPU no longer uses the buffer. The DMA-BUF keeps
        // the allocation alive for a consumer that still has it.
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}
