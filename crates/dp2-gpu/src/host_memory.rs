// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "Vulkan calls and mmap are unsafe; each block states what it relies on"
)]

use std::{
    ffi::c_void,
    os::fd::{AsFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::{NonNull, null_mut},
    sync::Arc,
    time::Duration,
};

use ash::vk;
use rustix::{
    fs::{MemfdFlags, SealFlags, fcntl_add_seals, ftruncate, memfd_create},
    mm::{MapFlags, ProtFlags, mmap, munmap},
};

use crate::{GpuContext, GpuError, MemoryPurpose};

/// A memfd that the GPU writes through an imported mapping, so a consumer
/// that maps the memfd reads the GPU's output without a copy, as
/// `docs/gpu-output-buffers.md` describes. The memfd is sealed against
/// growing and shrinking, and its size is rounded up to the device's
/// alignment for imported memory.
pub struct HostMemory {
    context: Arc<GpuContext>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapping: NonNull<c_void>,
    size: usize,
    fd: OwnedFd,
}

// SAFETY: the mapping is shared memory that lives as long as this value, and
// every method reads it or hands out the file descriptor; none mutates it
// through `&self` from the CPU.
unsafe impl Send for HostMemory {}
// SAFETY: as for `Send`.
unsafe impl Sync for HostMemory {}

impl HostMemory {
    /// Creates a memfd called `name` of at least `len` bytes and imports its
    /// mapping into the device.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::NoHostMemoryImport`] when the device cannot import
    /// host memory, [`GpuError::NoMemoryType`] when it offers no memory type
    /// for the mapping, [`GpuError::System`] when the memfd cannot be created
    /// or mapped, and [`GpuError::Vulkan`] when a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = HostMemory::new(&context, "dp2-output", 640 * 480 * 4)?;
    /// assert!(memory.len() >= 640 * 480 * 4);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn new(context: &Arc<GpuContext>, name: &str, len: usize) -> Result<Self, GpuError> {
        let (host, alignment) = context.host_memory().ok_or(GpuError::NoHostMemoryImport)?;
        let alignment = usize::try_from(*alignment).unwrap_or(usize::MAX).max(1);
        let size = len.max(1).div_ceil(alignment).saturating_mul(alignment);

        let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
        ftruncate(&fd, size as u64)?;
        fcntl_add_seals(&fd, SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL)?;
        // SAFETY: a new shared mapping of the whole memfd, which the memfd's
        // seals keep at `size` bytes.
        let mapping = unsafe {
            mmap(
                null_mut(),
                size,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &fd,
                0,
            )?
        };
        let mapping = NonNull::new(mapping).ok_or(GpuError::NoHostMemoryImport)?;
        let unmap = |err: GpuError| {
            // SAFETY: nothing else refers to the mapping yet.
            let _ = unsafe { munmap(mapping.as_ptr(), size) };
            err
        };

        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the mapping is live and aligned to the device's alignment.
        unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                host.device(),
                handle_type,
                mapping.as_ptr(),
                &raw mut properties,
            )
        }
        .result()
        .map_err(|err| unmap(err.into()))?;

        let device = context.device();
        let mut external_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external_info);
        // SAFETY: the create infos outlive the call.
        let buffer =
            unsafe { device.create_buffer(&info, None) }.map_err(|err| unmap(err.into()))?;
        let release_buffer = |err: GpuError| {
            // SAFETY: nothing uses the buffer yet.
            unsafe { device.destroy_buffer(buffer, None) };
            unmap(err)
        };
        // SAFETY: `buffer` was created from this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory_type = context
            .memory_type(
                vk::MemoryRequirements {
                    memory_type_bits: requirements.memory_type_bits & properties.memory_type_bits,
                    ..requirements
                },
                vk::MemoryPropertyFlags::empty(),
                MemoryPurpose::HostMemory,
            )
            .map_err(release_buffer)?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(mapping.as_ptr());
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(size as u64)
            .memory_type_index(memory_type)
            .push_next(&mut import);
        // SAFETY: the allocate infos outlive the call, and the mapping stays
        // live for as long as the memory exists, because `Drop` frees the
        // memory before it unmaps.
        let memory = unsafe { device.allocate_memory(&allocate, None) }
            .map_err(|err| release_buffer(err.into()))?;
        // SAFETY: the memory was allocated for this buffer.
        if let Err(err) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: nothing uses the memory yet.
            unsafe { device.free_memory(memory, None) };
            return Err(release_buffer(err.into()));
        }
        Ok(Self {
            context: Arc::clone(context),
            buffer,
            memory,
            mapping,
            size,
            fd,
        })
    }

    /// The memfd, which a consumer maps.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::os::fd::AsRawFd;
    ///
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = HostMemory::new(&context, "dp2-output", 4096)?;
    /// println!("memfd {}", memory.fd().as_raw_fd());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// The size of the memfd in bytes, which is at least the requested size.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// assert!(HostMemory::new(&context, "dp2-output", 100)?.len() >= 100);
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
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// assert!(!HostMemory::new(&context, "dp2-output", 1)?.is_empty());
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
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = HostMemory::new(&context, "dp2-output", 16)?;
    /// memory.fill(0)?.wait(Duration::from_secs(1))?;
    /// assert_eq!(memory.bytes()[0], 0);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is `size` bytes long and lives as long as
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
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = HostMemory::new(&context, "dp2-output", 16)?;
    /// let work = memory.fill(0xff00_ff00)?;
    /// assert!(work.wait(Duration::from_secs(1))?);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn fill(&self, value: u32) -> Result<GpuWork, GpuError> {
        let buffer = self.buffer;
        GpuWork::submit(&self.context, |device, command_buffer| {
            // SAFETY: the buffer is live and the command buffer is recording.
            unsafe { device.cmd_fill_buffer(command_buffer, buffer, 0, vk::WHOLE_SIZE, value) };
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // SAFETY: as above; the barrier makes the writes visible to the
            // CPU once the fence has signalled.
            unsafe {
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
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        let device = self.context.device();
        // SAFETY: work that writes the memory keeps a reference to it until
        // its fence signals, so the GPU no longer uses the buffer. The memory
        // goes before the mapping that it imports.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
            let _ = munmap(self.mapping.as_ptr(), self.size);
        }
    }
}

/// How the end of a [`GpuWork`] is observed. Exporting a fence as a
/// `sync_file` resets the fence, as `vkResetFences` would, so after the export
/// only the `sync_file` tells when the work has finished.
enum Completion {
    Fence,
    /// The `sync_file`, or `None` when the work had finished before the
    /// export.
    SyncFile(Option<OwnedFd>),
}

/// Work submitted to the GPU with a fence that can be exported as a
/// `sync_file`. Dropping it waits for the work, for at most a second, before
/// it frees the command buffer.
pub struct GpuWork {
    context: Arc<GpuContext>,
    fence: vk::Fence,
    pool: vk::CommandPool,
    completion: Completion,
}

impl GpuWork {
    /// Records commands with `record` into a new command buffer and submits
    /// it with an exportable fence.
    pub(crate) fn submit(
        context: &Arc<GpuContext>,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<Self, GpuError> {
        context.fence_fd().ok_or(GpuError::NoFenceExport)?;
        let device = context.device();
        let pool_info =
            vk::CommandPoolCreateInfo::default().queue_family_index(context.queue_family());
        // SAFETY: the create info outlives the call.
        let pool = unsafe { device.create_command_pool(&pool_info, None)? };
        let mut export = vk::ExportFenceCreateInfo::default()
            .handle_types(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        let fence_info = vk::FenceCreateInfo::default().push_next(&mut export);
        // SAFETY: the create infos outlive the call.
        let fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(fence) => fence,
            Err(err) => {
                // SAFETY: nothing uses the pool yet.
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(err.into());
            }
        };
        let work = Self {
            context: Arc::clone(context),
            fence,
            pool,
            completion: Completion::Fence,
        };
        let buffer_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the allocate info outlives the call.
        let command_buffer = unsafe { device.allocate_command_buffers(&buffer_info)? }[0];
        // SAFETY: the command buffer is new.
        unsafe {
            device.begin_command_buffer(
                command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        record(device, command_buffer);
        // SAFETY: recording began above.
        unsafe { device.end_command_buffer(command_buffer)? };
        let command_buffers = [command_buffer];
        let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        // SAFETY: the command buffer is recorded and refers to live objects,
        // which the caller keeps alive with this work, and the fence is new.
        unsafe { context.submit(&submit, fence)? };
        Ok(work)
    }

    /// Exports the fence as a `sync_file`, which becomes readable when the
    /// work finishes, and returns it. Returns `None` when the work has already
    /// finished. A second call returns the same `sync_file`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Vulkan`] when the export fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = HostMemory::new(&context, "dp2-output", 16)?;
    /// let mut work = memory.fill(0)?;
    /// match work.export_sync_file()? {
    ///     Some(fd) => println!("wait on {fd:?}"),
    ///     None => println!("already finished"),
    /// }
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn export_sync_file(&mut self) -> Result<Option<BorrowedFd<'_>>, GpuError> {
        if matches!(self.completion, Completion::Fence) {
            let fence_fd = self.context.fence_fd().ok_or(GpuError::NoFenceExport)?;
            let info = vk::FenceGetFdInfoKHR::default()
                .fence(self.fence)
                .handle_type(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
            // SAFETY: the fence was created exportable as a sync_file and has
            // been submitted.
            let fd = unsafe { fence_fd.get_fence_fd(&info)? };
            // SAFETY: a non-negative result is a new file descriptor that the
            // export hands over.
            let sync_file = (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) });
            self.completion = Completion::SyncFile(sync_file);
        }
        match &self.completion {
            Completion::SyncFile(sync_file) => Ok(sync_file.as_ref().map(AsFd::as_fd)),
            Completion::Fence => Ok(None),
        }
    }

    /// Whether the work has finished.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Vulkan`] when the device reports an error, as when
    /// it is lost.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let work = HostMemory::new(&context, "dp2-output", 16)?.fill(0)?;
    /// println!("finished: {}", work.is_finished()?);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn is_finished(&self) -> Result<bool, GpuError> {
        self.wait(Duration::ZERO)
    }

    /// Waits for the work for at most `timeout`, and returns whether it has
    /// finished.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Vulkan`] when the device reports an error, as when
    /// it is lost.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::time::Duration;
    ///
    /// use dp2_gpu::{GpuContext, HostMemory};
    ///
    /// let context = GpuContext::new()?;
    /// let work = HostMemory::new(&context, "dp2-output", 16)?.fill(0)?;
    /// assert!(work.wait(Duration::from_secs(1))?);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn wait(&self, timeout: Duration) -> Result<bool, GpuError> {
        match &self.completion {
            Completion::Fence => {
                let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
                let fences = [self.fence];
                // SAFETY: the fence belongs to this device.
                let waited = unsafe { self.context.device().wait_for_fences(&fences, true, nanos) };
                match waited {
                    Ok(()) => Ok(true),
                    Err(vk::Result::TIMEOUT) => Ok(false),
                    Err(err) => Err(err.into()),
                }
            }
            Completion::SyncFile(None) => Ok(true),
            Completion::SyncFile(Some(sync_file)) => {
                let timeout =
                    rustix::event::Timespec::try_from(timeout).unwrap_or(rustix::event::Timespec {
                        tv_sec: i64::MAX,
                        tv_nsec: 0,
                    });
                let mut fds = [rustix::event::PollFd::new(
                    sync_file,
                    rustix::event::PollFlags::IN,
                )];
                Ok(rustix::event::poll(&mut fds, Some(&timeout))? > 0)
            }
        }
    }
}

impl Drop for GpuWork {
    fn drop(&mut self) {
        let finished = self.wait(Duration::from_secs(1)).unwrap_or(false);
        if !finished {
            tracing::warn!("GPU work did not finish within a second; waiting for the device");
            let _ = self.context.wait_idle();
        }
        let device = self.context.device();
        // SAFETY: the work has finished, so nothing uses the fence or the
        // command buffer that the pool frees.
        unsafe {
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}
