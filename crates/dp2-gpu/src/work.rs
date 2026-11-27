// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "Vulkan calls are unsafe; each block states what it relies on"
)]

use std::{
    os::fd::{AsFd, BorrowedFd, FromRawFd, OwnedFd},
    sync::Arc,
    time::Duration,
};

use ash::vk;

use crate::{GpuContext, GpuError};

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
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let memory = ExportedMemory::new(&context, 16)?;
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
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let work = ExportedMemory::new(&context, 16)?.fill(0)?;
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
    /// use dp2_gpu::{ExportedMemory, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let work = ExportedMemory::new(&context, 16)?.fill(0)?;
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
