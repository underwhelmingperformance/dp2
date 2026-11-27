// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Memory for the output stream's buffers, which a consumer maps and a device
//! can write into, as `docs/gpu-output-buffers.md` describes.

use std::{os::fd::BorrowedFd, time::Duration};

use crate::{ErrorCause, PixelFormat, VideoFrame};

/// A device's write into an [`OutputMemory`] that may not have finished.
pub trait PendingWrite: Send {
    /// A file descriptor that becomes readable when the write finishes, such
    /// as a `sync_file`, or `None` when the write has already finished.
    ///
    /// # Errors
    ///
    /// Returns the device's error when it cannot export one.
    fn sync_file(&mut self) -> Result<Option<BorrowedFd<'_>>, ErrorCause>;

    /// Waits for the write for at most `timeout`, and returns whether it has
    /// finished.
    ///
    /// # Errors
    ///
    /// Returns the device's error, as when the device is lost.
    fn wait(&self, timeout: Duration) -> Result<bool, ErrorCause>;
}

/// The memory of one output buffer: a file that a consumer maps.
pub trait OutputMemory: Send + Sync {
    /// The file that a consumer maps.
    fn fd(&self) -> BorrowedFd<'_>;

    /// The size of the file in bytes.
    fn len(&self) -> usize;

    /// Whether the memory is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes `frame` into the memory on the device, when the frame is on the
    /// device and laid out as `format` with rows of `stride` bytes. Returns
    /// `None` when the frame needs the CPU, which then encodes it into the
    /// consumer's mapping.
    ///
    /// # Errors
    ///
    /// Returns the device's error when the write cannot be submitted.
    fn write_on_device(
        &self,
        frame: &VideoFrame,
        format: PixelFormat,
        stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause>;
}

/// Dependency-injection port that creates [`OutputMemory`] for the output
/// stream's buffers.
pub trait OutputMemoryAllocator: Send + Sync {
    /// Creates memory called `name` of at least `len` bytes. Returns `None`
    /// when the device cannot provide such memory. The stream then uses its
    /// own buffers.
    fn allocate(&self, name: &str, len: usize) -> Option<Box<dyn OutputMemory>>;
}
