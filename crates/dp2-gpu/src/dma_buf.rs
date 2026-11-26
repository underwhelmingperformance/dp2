// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "Vulkan calls, mmap and the DMA-BUF ioctl are unsafe; each block states what it relies on"
)]

use std::{
    os::fd::{AsRawFd, BorrowedFd, IntoRawFd},
    ptr::NonNull,
    sync::Arc,
};

use ash::vk;
use rustix::{
    fs::{SeekFrom, fstat, seek},
    ioctl::{Setter, ioctl, opcode},
    mm::{MapFlags, ProtFlags, mmap, munmap},
};

use crate::{GpuContext, GpuError, MemoryPurpose};

/// `struct dma_buf_sync` from `linux/dma-buf.h`.
#[repr(C)]
struct DmaBufSync {
    flags: u64,
}

const DMA_BUF_SYNC_READ: u64 = 1;
const DMA_BUF_SYNC_START: u64 = 0;
const DMA_BUF_SYNC_END: u64 = 4;
const DMA_BUF_IOCTL_SYNC: rustix::ioctl::Opcode = opcode::write::<DmaBufSync>(b'b', 0);

/// The inode of the DMA-BUF `fd`. Every DMA-BUF has its own inode, so the
/// inode tells two buffers apart even when a file descriptor number is
/// reused.
pub(crate) fn inode(fd: BorrowedFd<'_>) -> Result<u64, GpuError> {
    Ok(fstat(fd)?.st_ino)
}

/// The size of the DMA-BUF `fd` in bytes.
pub(crate) fn size(fd: BorrowedFd<'_>) -> Result<u64, GpuError> {
    Ok(seek(fd, SeekFrom::End(0))?)
}

/// The whole of a DMA-BUF, imported as a Vulkan storage buffer.
pub(crate) struct ImportedDmaBuf {
    context: Arc<GpuContext>,
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl ImportedDmaBuf {
    /// Imports the DMA-BUF `fd`.
    pub(crate) fn new(context: &Arc<GpuContext>, fd: BorrowedFd<'_>) -> Result<Self, GpuError> {
        let external = context.external_memory().ok_or(GpuError::NoDmaBufImport)?;
        let device = context.device();
        let size = size(fd)?;
        let handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut properties = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: the file descriptor is open for the duration of the call.
        unsafe {
            external.get_memory_fd_properties(handle_type, fd.as_raw_fd(), &mut properties)?;
        }
        let mut external_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external_info);
        // SAFETY: the create infos outlive the call.
        let buffer = unsafe { device.create_buffer(&info, None)? };
        let memory = allocate(context, buffer, fd, properties.memory_type_bits);
        let memory = match memory {
            Ok(memory) => memory,
            Err(err) => {
                // SAFETY: nothing uses the buffer yet.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        // SAFETY: the memory was allocated for this buffer's requirements.
        if let Err(err) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: nothing uses the buffer or the memory yet.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(err.into());
        }
        Ok(Self {
            context: Arc::clone(context),
            buffer,
            memory,
        })
    }
}

/// Allocates memory for `buffer` that imports a duplicate of `fd`. Vulkan
/// owns the duplicate only when the allocation succeeds.
fn allocate(
    context: &Arc<GpuContext>,
    buffer: vk::Buffer,
    fd: BorrowedFd<'_>,
    importable: u32,
) -> Result<vk::DeviceMemory, GpuError> {
    let device = context.device();
    // SAFETY: `buffer` was created from this device.
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let memory_type = context.memory_type(
        vk::MemoryRequirements {
            memory_type_bits: requirements.memory_type_bits & importable,
            ..requirements
        },
        vk::MemoryPropertyFlags::empty(),
        MemoryPurpose::DmaBuf,
    )?;
    let duplicate = fd.try_clone_to_owned()?;
    let mut import = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        .fd(duplicate.as_raw_fd());
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(memory_type)
        .push_next(&mut dedicated)
        .push_next(&mut import);
    // SAFETY: the allocate infos outlive the call, and the file descriptor is
    // a DMA-BUF whose memory types include `memory_type`.
    let memory = unsafe { device.allocate_memory(&info, None)? };
    // The allocation now owns the duplicate.
    let _ = duplicate.into_raw_fd();
    Ok(memory)
}

impl Drop for ImportedDmaBuf {
    fn drop(&mut self) {
        let device = self.context.device();
        // SAFETY: the importer waits for each submission before it drops an
        // import, so the GPU no longer uses the buffer.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// The first bytes of a DMA-BUF, mapped for reading on the CPU between
/// `DMA_BUF_IOCTL_SYNC` calls, as the kernel's DMA-BUF documentation
/// requires.
pub(crate) struct MappedDmaBuf<'fd> {
    fd: BorrowedFd<'fd>,
    pointer: NonNull<u8>,
    len: usize,
}

impl<'fd> MappedDmaBuf<'fd> {
    /// Maps the first `len` bytes of `fd` and starts a read.
    pub(crate) fn new(fd: BorrowedFd<'fd>, len: usize) -> Result<Self, GpuError> {
        // SAFETY: a new read-only shared mapping of a file descriptor does not
        // alias any Rust memory.
        let pointer = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ,
                MapFlags::SHARED,
                fd,
                0,
            )?
        };
        let pointer = NonNull::new(pointer.cast::<u8>()).ok_or(GpuError::NoDmaBufImport)?;
        let mapped = Self { fd, pointer, len };
        mapped.sync(DMA_BUF_SYNC_START)?;
        Ok(mapped)
    }

    /// The mapped bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping covers `len` readable bytes until it drops.
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.len) }
    }

    fn sync(&self, phase: u64) -> Result<(), GpuError> {
        let sync = DmaBufSync {
            flags: DMA_BUF_SYNC_READ | phase,
        };
        // SAFETY: DMA_BUF_IOCTL_SYNC takes a `struct dma_buf_sync`.
        unsafe { ioctl(self.fd, Setter::<DMA_BUF_IOCTL_SYNC, DmaBufSync>::new(sync))? };
        Ok(())
    }
}

impl Drop for MappedDmaBuf<'_> {
    fn drop(&mut self) {
        let _ = self.sync(DMA_BUF_SYNC_END);
        // SAFETY: the mapping was created with this pointer and length, and
        // `bytes` borrows `self`, so nothing reads it after this.
        let _ = unsafe { munmap(self.pointer.as_ptr().cast(), self.len) };
    }
}
