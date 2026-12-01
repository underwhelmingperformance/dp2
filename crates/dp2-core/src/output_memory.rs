// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Memory for the output stream's buffers, which a consumer maps and a device
//! can write into, as `docs/gpu-output-buffers.md` describes.

use std::{os::fd::BorrowedFd, time::Duration};

use crate::{Dimensions, ErrorCause, PixelFormat, VideoFrame};

/// What kind of file an [`OutputMemory`] gives a consumer, which decides how
/// PipeWire describes the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    /// A DMA-BUF, which a consumer imports or maps.
    DmaBuf,
    /// A memfd, which a consumer maps.
    MemFd,
}

/// A device's write into an [`OutputMemory`] that may not have finished.
pub trait PendingWrite: Send + Sync {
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

    /// What kind of file [`OutputMemory::fd`] is.
    fn kind(&self) -> OutputKind;

    /// The size of the file in bytes.
    fn len(&self) -> usize;

    /// Whether the memory is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Calls `write` with the memory's bytes, so the CPU can encode a frame
    /// into them. Call it only while no device write into the memory is
    /// pending and no consumer has the buffer.
    fn write_with(&self, write: &mut dyn FnMut(&mut [u8]));

    /// Writes `frame` into the memory on the device with the requested
    /// `dimensions`, pixel `format`, and row `stride` in bytes. Returns
    /// `None` when the CPU must encode the frame into the consumer's mapping.
    ///
    /// # Errors
    ///
    /// Returns the device's error when the write cannot be submitted.
    fn write_on_device(
        &self,
        frame: &VideoFrame,
        dimensions: Dimensions,
        format: PixelFormat,
        stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause>;
}

/// Dependency-injection port that creates [`OutputMemory`] for the output
/// stream's buffers.
pub trait OutputMemoryAllocator: Send + Sync {
    /// Creates memory of `kind` called `name` of at least `len` bytes.
    /// Returns `None` when such memory cannot be created.
    fn allocate(&self, kind: OutputKind, name: &str, len: usize) -> Option<Box<dyn OutputMemory>>;
}
