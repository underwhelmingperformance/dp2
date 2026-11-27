// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "mapping the memfd is unsafe; each block states what it relies on"
)]

use std::{
    ffi::c_void,
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    ptr::{NonNull, null_mut},
};

use dp2_core::{ErrorCause, OutputKind, OutputMemory, PendingWrite, PixelFormat, VideoFrame};
use rustix::{
    fs::{MemfdFlags, SealFlags, fcntl_add_seals, ftruncate, memfd_create},
    mm::{MapFlags, ProtFlags, mmap, munmap},
};

use crate::GpuError;

/// A memfd mapped for the CPU, for output buffers that a consumer accepts
/// only as memory, as `docs/gpu-output-buffers.md` describes. It is sealed
/// against growing and shrinking.
pub struct MappedMemfd {
    fd: OwnedFd,
    mapping: NonNull<c_void>,
    size: usize,
}

// SAFETY: the mapping lives as long as this value. The CPU writes it only
// through `write_with`, whose callers guarantee exclusive use.
unsafe impl Send for MappedMemfd {}
// SAFETY: as for `Send`.
unsafe impl Sync for MappedMemfd {}

impl MappedMemfd {
    /// Creates a memfd called `name` of `len` bytes and maps it.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::System`] when the memfd cannot be created or
    /// mapped.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::MappedMemfd;
    ///
    /// let memfd = MappedMemfd::new("dp2-output", 4096)?;
    /// assert_eq!(memfd.len(), 4096);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    pub fn new(name: &str, len: usize) -> Result<Self, GpuError> {
        let size = len.max(1);
        let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
        ftruncate(&fd, size as u64)?;
        fcntl_add_seals(&fd, SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL)?;
        // SAFETY: a new shared mapping of the whole memfd, which its seals
        // keep at `size` bytes.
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
        let mapping = NonNull::new(mapping).ok_or(GpuError::System(rustix::io::Errno::NOMEM))?;
        Ok(Self { fd, mapping, size })
    }

    /// The size of the memfd in bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::MappedMemfd;
    ///
    /// assert_eq!(MappedMemfd::new("dp2-output", 10)?.len(), 10);
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.size
    }

    /// Whether the memfd is empty, which it never is.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::MappedMemfd;
    ///
    /// assert!(!MappedMemfd::new("dp2-output", 1)?.is_empty());
    /// # Ok::<(), dp2_gpu::GpuError>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl Drop for MappedMemfd {
    fn drop(&mut self) {
        // SAFETY: nothing refers to the mapping once its owner drops.
        let _ = unsafe { munmap(self.mapping.as_ptr(), self.size) };
    }
}

impl OutputMemory for MappedMemfd {
    fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    fn kind(&self) -> OutputKind {
        OutputKind::MemFd
    }

    fn len(&self) -> usize {
        self.size
    }

    fn write_with(&self, write: &mut dyn FnMut(&mut [u8])) {
        // SAFETY: the mapping covers `size` bytes, and the caller guarantees
        // that nothing else writes or reads it meanwhile.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(self.mapping.as_ptr().cast::<u8>(), self.size)
        };
        write(bytes);
    }

    fn write_on_device(
        &self,
        _frame: &VideoFrame,
        _format: PixelFormat,
        _stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::{fs::File, os::unix::fs::FileExt};

    use dp2_core::{OutputKind, OutputMemory};
    use pretty_assertions::assert_eq;

    use super::MappedMemfd;

    #[test]
    fn bytes_written_through_the_mapping_reach_the_memfd() -> Result<(), Box<dyn std::error::Error>>
    {
        let memfd = MappedMemfd::new("dp2-test-output", 8)?;

        memfd.write_with(&mut |bytes| bytes.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]));
        let mut read = vec![0; 8];
        File::from(memfd.fd().try_clone_to_owned()?).read_exact_at(&mut read, 0)?;

        assert_eq!(
            (memfd.kind(), read),
            (OutputKind::MemFd, vec![1, 2, 3, 4, 5, 6, 7, 8])
        );
        Ok(())
    }
}
