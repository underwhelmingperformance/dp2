// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "the frame's mapped memory is shared between threads; the impl states why that is sound"
)]

use std::{
    any::Any,
    fmt,
    sync::{Arc, Mutex, PoisonError, Weak},
};

use ash::vk;
use dp2_core::{DeviceFrame, Dimensions, ErrorCause, PixelFormat};

use crate::{FrameLayout, GpuContext, GpuError, MemoryPurpose, resources::HostBuffer};

/// The buffers of a pool that no frame uses.
type FreeBuffers = Mutex<Vec<HostBuffer>>;

/// Buffers for frames of one size. A frame's buffer returns to the pool when
/// the last reference to the frame drops, so the pool never hands out a
/// buffer that a kept frame, such as the preview's, still uses.
pub(crate) struct FramePool {
    context: Arc<GpuContext>,
    len: usize,
    free: Arc<FreeBuffers>,
}

impl FramePool {
    /// A pool of buffers for packed four-byte frames of `dimensions`.
    pub(crate) fn new(context: &Arc<GpuContext>, dimensions: Dimensions) -> Self {
        Self {
            context: Arc::clone(context),
            len: dimensions.pixel_count() * 4,
            free: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// A buffer that no frame uses, allocating one if every buffer is in
    /// use.
    pub(crate) fn take(&self) -> Result<PooledBuffer, GpuError> {
        let reused = self
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        let buffer = match reused {
            Some(buffer) => buffer,
            None => HostBuffer::new(
                &self.context,
                self.len,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryPurpose::Readback,
            )?,
        };
        Ok(PooledBuffer {
            buffer: Some(buffer),
            pool: Arc::downgrade(&self.free),
        })
    }
}

/// A buffer from a [`FramePool`], which returns to the pool when it drops.
pub(crate) struct PooledBuffer {
    /// Always `Some` until the buffer drops.
    buffer: Option<HostBuffer>,
    pool: Weak<FreeBuffers>,
}

impl PooledBuffer {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer
            .as_ref()
            .map_or(vk::Buffer::null(), |buffer| buffer.buffer)
    }

    fn bytes(&self) -> &[u8] {
        self.buffer.as_ref().map_or(&[], HostBuffer::bytes)
    }

    fn is_on(&self, context: &Arc<GpuContext>) -> bool {
        self.buffer
            .as_ref()
            .is_some_and(|buffer| Arc::ptr_eq(buffer.context(), context))
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let (Some(buffer), Some(pool)) = (self.buffer.take(), self.pool.upgrade()) {
            pool.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(buffer);
        }
    }
}

/// A frame's pixels in a GPU buffer, tightly packed as RGBA or BGRA. The
/// buffer is host-visible, cached memory, so a download is one copy.
pub struct GpuFrame {
    buffer: PooledBuffer,
    /// [`PixelFormat::Rgba8`] or [`PixelFormat::Bgra8`].
    format: PixelFormat,
    dimensions: Dimensions,
}

impl GpuFrame {
    /// Wraps `buffer`, which a finished submission filled with a frame of
    /// `dimensions`, in BGRA when `bgra` is true and RGBA otherwise, and
    /// made visible to the host.
    pub(crate) const fn new(buffer: PooledBuffer, bgra: bool, dimensions: Dimensions) -> Self {
        Self {
            buffer,
            format: if bgra {
                PixelFormat::Bgra8
            } else {
                PixelFormat::Rgba8
            },
            dimensions,
        }
    }

    /// The buffer that contains the pixels.
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer.buffer()
    }

    /// Whether the frame's buffer belongs to the device of `context`, so a
    /// pass on that device can read it.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, FrameImporter};
    /// use dp2_gpu::{GpuContext, GpuFrame, GpuImporter, LazyGpuContext};
    ///
    /// let lazy = Arc::new(LazyGpuContext::new(false));
    /// let raw = [1, 2, 3];
    /// let captured = CapturedFrame::new(Dimensions::new(1, 1)?, CaptureFormat::Rgb, &raw, 0, 0, 1);
    /// let frame = GpuImporter::new(Arc::clone(&lazy)).import(&captured)?;
    /// let on_gpu = frame
    ///     .device()
    ///     .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>());
    /// assert!(on_gpu.is_some_and(|gpu| lazy.get().is_some_and(|context| gpu.is_on(context))));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn is_on(&self, context: &Arc<GpuContext>) -> bool {
        self.buffer.is_on(context)
    }

    /// How the pixels are laid out.
    pub(crate) const fn layout(&self) -> FrameLayout {
        match self.format {
            PixelFormat::Bgra8 => FrameLayout::Bgra8,
            PixelFormat::Rgba8 | PixelFormat::Rgb8 | PixelFormat::Bgr8 => FrameLayout::Rgba8,
        }
    }
}

impl fmt::Debug for GpuFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuFrame")
            .field("buffer", &self.buffer())
            .field("format", &self.format)
            .field("dimensions", &self.dimensions)
            .finish()
    }
}

// SAFETY: the mapped memory is written only by the submission that filled it,
// which finished before the frame was created, and the buffer returns to its
// pool, where it can be written again, only when the frame drops. Every
// thread that shares the frame only reads the memory.
unsafe impl Sync for GpuFrame {}

impl DeviceFrame for GpuFrame {
    fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    fn format(&self) -> PixelFormat {
        self.format
    }

    fn download(&self) -> Result<Vec<u8>, ErrorCause> {
        Ok(self.buffer.bytes().to_vec())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
