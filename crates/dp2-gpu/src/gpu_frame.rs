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
    time::Duration,
};

use ash::vk;
use dp2_core::{DeviceFrame, Dimensions, ErrorCause, PixelFormat};

use crate::{
    Frame, FrameLayout, GpuContext, GpuError, MemoryPurpose,
    pass::{SubmissionFence, buffer_barrier},
    resources::HostBuffer,
};

/// The stages that read a finished frame: the host, which downloads it, and
/// later compute and transfer commands on the queue, which read it as a
/// pass's input.
pub(crate) const FRAME_READERS: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::HOST.as_raw()
        | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags::TRANSFER.as_raw(),
);

/// The barrier that makes a compute shader's writes to a frame's `buffer`
/// visible to every reader in [`FRAME_READERS`]. A barrier's second scope
/// includes commands in later submissions on the queue, so passes that read
/// the frame later need no barrier of their own.
pub(crate) fn frame_barrier(buffer: vk::Buffer) -> vk::BufferMemoryBarrier<'static> {
    buffer_barrier(
        buffer,
        vk::AccessFlags::SHADER_WRITE,
        vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
    )
}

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
///
/// The submission that writes the frame may still be running. Later commands
/// on the queue can read the frame without waiting, and a read on the CPU
/// waits for the submission first.
pub struct GpuFrame {
    /// The submission that writes the frame, or `None` when it had finished
    /// before the frame was created. It drops before the buffer, so the
    /// buffer returns to its pool only after the submission has finished or
    /// while the pass still waits for it.
    fence: Option<Arc<SubmissionFence>>,
    buffer: PooledBuffer,
    /// [`PixelFormat::Rgba8`] or [`PixelFormat::Bgra8`].
    format: PixelFormat,
    dimensions: Dimensions,
    /// A smaller copy that the same submission writes, which previews read.
    thumbnail: Option<Arc<GpuFrame>>,
}

impl GpuFrame {
    /// Wraps `buffer`, which a finished submission filled with a frame of
    /// `dimensions`, in BGRA when `bgra` is true and RGBA otherwise, and
    /// made visible to the host.
    pub(crate) const fn new(buffer: PooledBuffer, bgra: bool, dimensions: Dimensions) -> Self {
        Self {
            fence: None,
            buffer,
            format: if bgra {
                PixelFormat::Bgra8
            } else {
                PixelFormat::Rgba8
            },
            dimensions,
            thumbnail: None,
        }
    }

    /// Wraps `buffer`, which the submission of `fence` fills with a frame of
    /// `dimensions` and makes visible to the host, in BGRA when `bgra` is true
    /// and RGBA otherwise.
    pub(crate) fn submitted(
        buffer: PooledBuffer,
        bgra: bool,
        dimensions: Dimensions,
        fence: Arc<SubmissionFence>,
    ) -> Self {
        Self {
            fence: Some(fence),
            ..Self::new(buffer, bgra, dimensions)
        }
    }

    /// Gives the frame `thumbnail`, a smaller copy that the same submission
    /// writes.
    pub(crate) fn with_thumbnail(mut self, thumbnail: Self) -> Self {
        self.thumbnail = Some(Arc::new(thumbnail));
        self
    }

    /// Keeps `object`, such as a frame that the submission reads, until the
    /// submission that writes this frame has finished.
    pub(crate) fn keep_until_written(&self, object: impl Any + Send + Sync) {
        if let Some(fence) = &self.fence {
            fence.keep(object);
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
    /// use dp2_gpu::{GpuContext, GpuFrame, GpuImporter, GpuPolicy, LazyGpuContext};
    ///
    /// let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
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

    /// The pixels, tightly packed in the frame's [`DeviceFrame::format`],
    /// once the submission that writes them has finished.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Vulkan`] when the device reports an error while
    /// the frame waits for its submission, as when the device is lost.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, FrameImporter};
    /// use dp2_gpu::{GpuFrame, GpuImporter, GpuPolicy, LazyGpuContext};
    ///
    /// let raw = [10, 20, 30];
    /// let captured = CapturedFrame::new(Dimensions::new(1, 1)?, CaptureFormat::Rgb, &raw, 0, 0, 1);
    /// let frame =
    ///     GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any))).import(&captured)?;
    /// let gpu = frame
    ///     .device()
    ///     .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
    ///     .ok_or("the frame is not on the GPU")?;
    /// assert_eq!(gpu.bytes()?, &[10, 20, 30, 255]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn bytes(&self) -> Result<&[u8], GpuError> {
        if let Some(fence) = &self.fence {
            fence.wait(Duration::MAX)?;
        }
        Ok(self.buffer.bytes())
    }

    /// How the pixels are laid out.
    pub(crate) const fn layout(&self) -> FrameLayout {
        match self.format {
            PixelFormat::Bgra8 => FrameLayout::Bgra8,
            PixelFormat::Rgba8 | PixelFormat::Rgb8 | PixelFormat::Bgr8 => FrameLayout::Rgba8,
        }
    }
}

/// The frame that a pass reads: bytes in host memory, which the pass
/// uploads, or a frame that is already on the pass's device.
#[derive(Debug, Clone, Copy)]
pub enum PassInput<'a> {
    /// Bytes in host memory.
    Host(Frame<'a>),
    /// A frame on the GPU.
    Gpu(&'a GpuFrame),
}

impl PassInput<'_> {
    pub(crate) fn layout(&self) -> FrameLayout {
        match self {
            Self::Host(frame) => frame.layout(),
            Self::Gpu(frame) => frame.layout(),
        }
    }

    pub(crate) fn dimensions(&self) -> Dimensions {
        match self {
            Self::Host(frame) => frame.dimensions(),
            Self::Gpu(frame) => frame.dimensions,
        }
    }
}

impl<'a> From<Frame<'a>> for PassInput<'a> {
    fn from(frame: Frame<'a>) -> Self {
        Self::Host(frame)
    }
}

impl<'a, 'b: 'a> From<&'a Frame<'b>> for PassInput<'a> {
    fn from(frame: &'a Frame<'b>) -> Self {
        Self::Host(*frame)
    }
}

impl<'a> From<&'a GpuFrame> for PassInput<'a> {
    fn from(frame: &'a GpuFrame) -> Self {
        Self::Gpu(frame)
    }
}

impl fmt::Debug for GpuFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuFrame")
            .field("buffer", &self.buffer())
            .field("format", &self.format)
            .field("dimensions", &self.dimensions)
            .field("submitted", &self.fence.is_some())
            .field("thumbnail", &self.thumbnail)
            .finish()
    }
}

// SAFETY: the mapped memory is written only by the submission that fills it,
// and `bytes` reads it only after waiting for that submission. The buffer
// returns to its pool, where it can be written again, only when the frame
// drops. Every thread that shares the frame only reads the memory.
unsafe impl Sync for GpuFrame {}

impl DeviceFrame for GpuFrame {
    fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    fn format(&self) -> PixelFormat {
        self.format
    }

    fn download(&self) -> Result<Vec<u8>, ErrorCause> {
        Ok(self.bytes().map_err(ErrorCause::new)?.to_vec())
    }

    fn mapped_bytes(&self) -> Result<Option<&[u8]>, ErrorCause> {
        self.bytes().map(Some).map_err(ErrorCause::new)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn thumbnail(&self) -> Option<Arc<dyn DeviceFrame>> {
        self.thumbnail
            .clone()
            .map(|thumbnail| thumbnail as Arc<dyn DeviceFrame>)
    }
}
