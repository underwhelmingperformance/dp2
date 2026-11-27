// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "recording the copy is a Vulkan call; the block states what it relies on"
)]

use std::{os::fd::BorrowedFd, sync::Arc, time::Duration};

use ash::vk;
use dp2_core::{
    DeviceFrame, ErrorCause, OutputKind, OutputMemory, OutputMemoryAllocator, PendingWrite,
    PixelFormat, VideoFrame,
};
use tracing::warn;

use crate::{ExportedMemory, GpuFrame, GpuWork, LazyGpuContext, MappedMemfd};

/// An [`OutputMemoryAllocator`] that creates [`ExportedMemory`] on the shared
/// GPU, when the GPU can export DMA-BUFs and fences, and [`MappedMemfd`]s.
pub struct GpuOutputAllocator {
    context: Arc<LazyGpuContext>,
}

impl GpuOutputAllocator {
    /// An allocator on the GPU of `context`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::{GpuOutputAllocator, LazyGpuContext};
    ///
    /// let _allocator = GpuOutputAllocator::new(LazyGpuContext::shared());
    /// ```
    #[must_use]
    pub const fn new(context: Arc<LazyGpuContext>) -> Self {
        Self { context }
    }
}

impl OutputMemoryAllocator for GpuOutputAllocator {
    fn allocate(&self, kind: OutputKind, name: &str, len: usize) -> Option<Box<dyn OutputMemory>> {
        if kind == OutputKind::MemFd {
            return match MappedMemfd::new(name, len) {
                Ok(memfd) => Some(Box::new(memfd)),
                Err(err) => {
                    warn!(error = %err, "could not create a memfd output buffer");
                    None
                }
            };
        }
        let context = self.context.get()?;
        if !(context.can_export_dma_buf() && context.can_export_fences()) {
            return None;
        }
        match ExportedMemory::new(context, len) {
            Ok(memory) => Some(Box::new(memory)),
            Err(err) => {
                warn!(error = %err, "could not create GPU output memory");
                None
            }
        }
    }
}

/// A copy of a frame into [`ExportedMemory`] on the GPU. It keeps the frame,
/// whose buffer returns to its pool when the frame drops, until the copy has
/// finished.
struct DeviceWrite {
    work: GpuWork,
    _frame: VideoFrame,
}

impl PendingWrite for DeviceWrite {
    fn sync_file(&mut self) -> Result<Option<BorrowedFd<'_>>, ErrorCause> {
        self.work.export_sync_file().map_err(ErrorCause::new)
    }

    fn wait(&self, timeout: Duration) -> Result<bool, ErrorCause> {
        self.work.wait(timeout).map_err(ErrorCause::new)
    }
}

impl OutputMemory for ExportedMemory {
    fn fd(&self) -> BorrowedFd<'_> {
        self.dma_buf()
    }

    fn kind(&self) -> OutputKind {
        OutputKind::DmaBuf
    }

    fn write_with(&self, write: &mut dyn FnMut(&mut [u8])) {
        // SAFETY: the mapping covers the buffer, and the caller guarantees
        // that no device write is pending and no consumer has the buffer.
        let bytes = unsafe { std::slice::from_raw_parts_mut(self.mapping_ptr(), Self::len(self)) };
        write(bytes);
    }

    fn len(&self) -> usize {
        Self::len(self)
    }

    fn write_on_device(
        &self,
        frame: &VideoFrame,
        format: PixelFormat,
        stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause> {
        let Some(gpu) = frame
            .device()
            .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        else {
            return Ok(None);
        };
        let dimensions = DeviceFrame::dimensions(gpu);
        let packed = dimensions.width() as usize * 4;
        let size = packed * dimensions.height() as usize;
        if !gpu.is_on(self.context()) || DeviceFrame::format(gpu) != format || stride != packed {
            return Ok(None);
        }
        if size > Self::len(self) {
            return Ok(None);
        }
        let (source, target) = (gpu.buffer(), self.buffer());
        let work = GpuWork::submit(self.context(), |device, command_buffer| {
            let region = vk::BufferCopy::default().size(size as u64);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // SAFETY: both buffers are live for the whole submission, because
            // the write keeps the frame and the output buffer table keeps the
            // memory, and the command buffer is recording.
            unsafe {
                device.cmd_copy_buffer(command_buffer, source, target, &[region]);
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
        .map_err(ErrorCause::new)?;
        Ok(Some(Box::new(DeviceWrite {
            work,
            _frame: frame.clone(),
        })))
    }
}
