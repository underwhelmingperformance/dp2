// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "Vulkan calls are unsafe, and the buffer's mapping is read through a raw pointer; each block states what it relies on"
)]

use std::{any::Any, fmt, os::fd::BorrowedFd, sync::Arc};

use ash::vk;
use dp2_core::{DeviceDepth, Dimensions};
use zerocopy::IntoBytes;

use crate::{ExportedMemory, GpuContext, GpuError, pass::Submission};

/// The values of a depth map in a buffer on the GPU: one `f32` in metres for
/// each pixel, row by row. Another API on the same GPU, such as an inference
/// runtime, imports the buffer's DMA-BUF and writes the values, and the
/// passes of this crate read them where they are, as
/// `docs/inference-tensors.md` describes. A [`DepthBufferPool`] allocates
/// the buffers and says when the other API can write one.
///
/// # Examples
///
/// ```no_run
/// use std::sync::Arc;
///
/// use dp2_core::{DepthMap, Dimensions};
/// use dp2_gpu::{DepthBufferPool, GpuContext};
///
/// let context = GpuContext::new()?;
/// let dimensions = Dimensions::new(640, 480)?;
/// let mut pool = DepthBufferPool::new(&context, dimensions)?;
/// let buffer = pool.lend()?.ok_or("every buffer is in use")?;
/// // Another API imports `buffer.dma_buf()` and writes the depth.
/// pool.take_back(&buffer)?;
/// let map = DepthMap::on_device(dimensions, buffer, 500.0)?;
/// assert!(map.device().is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DepthBuffer {
    memory: ExportedMemory,
    values: usize,
}

impl fmt::Debug for DepthBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DepthBuffer")
            .field("values", &self.values)
            .finish_non_exhaustive()
    }
}

impl DepthBuffer {
    fn new(context: &Arc<GpuContext>, dimensions: Dimensions) -> Result<Self, GpuError> {
        let values = dimensions.pixel_count();
        Ok(Self {
            // An effect on the CPU reads the values through the mapping.
            memory: ExportedMemory::for_host_reads(context, values * size_of::<f32>())?,
            values,
        })
    }

    /// The DMA-BUF with the values, which the other API imports.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::os::fd::AsRawFd;
    ///
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthBufferPool, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let mut pool = DepthBufferPool::new(&context, Dimensions::new(640, 480)?)?;
    /// let buffer = pool.lend()?.ok_or("every buffer is in use")?;
    /// println!("DMA-BUF {}", buffer.dma_buf().as_raw_fd());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn dma_buf(&self) -> BorrowedFd<'_> {
        self.memory.dma_buf()
    }

    /// The size of the buffer in bytes. The DMA-BUF can be larger.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthBufferPool, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let mut pool = DepthBufferPool::new(&context, Dimensions::new(640, 480)?)?;
    /// let buffer = pool.lend()?.ok_or("every buffer is in use")?;
    /// assert_eq!(buffer.byte_len(), 640 * 480 * 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.memory.len()
    }

    /// The device that allocated the buffer.
    pub(crate) const fn context(&self) -> &Arc<GpuContext> {
        self.memory.context()
    }

    /// The buffer that passes read the values from.
    pub(crate) const fn buffer(&self) -> vk::Buffer {
        self.memory.buffer()
    }
}

impl DeviceDepth for DepthBuffer {
    fn len(&self) -> usize {
        self.values
    }

    fn download(&self) -> Arc<[f32]> {
        let mut values: Arc<[f32]> = std::iter::repeat_n(0.0, self.values).collect();
        let target = Arc::make_mut(&mut values).as_mut_bytes();
        // SAFETY: the mapping covers at least `values` floats and lives as
        // long as `self`, and `target` is new memory of that length. The
        // other API's process can write the memory at any time, so the copy
        // reads it through the raw pointer and makes no reference to it.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.memory.mapping_ptr().cast_const(),
                target.as_mut_ptr(),
                target.len(),
            );
        }
        values
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Which way a buffer changes hands between the device's queue family and
/// `VK_QUEUE_FAMILY_EXTERNAL`, which Vulkan uses for other APIs on the same
/// device.
#[derive(Clone, Copy)]
enum Handover {
    /// The queue family hands the buffer to the other API, which writes it.
    Lend,
    /// The queue family takes the written buffer, and passes read it.
    TakeBack,
}

/// The depth buffers that one writer fills, one for each depth map that is
/// in use. A buffer is free again once every depth map that refers to it has
/// been dropped.
///
/// # Examples
///
/// ```no_run
/// use dp2_core::Dimensions;
/// use dp2_gpu::{DepthBufferPool, GpuContext};
///
/// let context = GpuContext::new()?;
/// let mut pool = DepthBufferPool::new(&context, Dimensions::new(640, 480)?)?;
/// assert!(pool.lend()?.is_some());
/// # Ok::<(), dp2_gpu::GpuError>(())
/// ```
pub struct DepthBufferPool {
    context: Arc<GpuContext>,
    dimensions: Dimensions,
    buffers: Vec<Arc<DepthBuffer>>,
    handover: Submission,
}

impl fmt::Debug for DepthBufferPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DepthBufferPool")
            .field("dimensions", &self.dimensions)
            .field("buffers", &self.buffers.len())
            .finish_non_exhaustive()
    }
}

impl DepthBufferPool {
    /// The largest number of buffers. The pipeline keeps a depth map for the
    /// frames that follow it, each effect pass keeps the map that it last
    /// read, and a map is in flight between the estimator and the pipeline,
    /// so a few buffers are in use at a time.
    const LIMIT: usize = 6;

    /// A pool of buffers for depth maps of `dimensions`, which allocates
    /// each buffer when it is first needed.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::NoDmaBufExport`] when the device cannot export a
    /// DMA-BUF, and [`GpuError::Vulkan`] when a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthBufferPool, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let pool = DepthBufferPool::new(&context, Dimensions::new(640, 480)?)?;
    /// assert_eq!(pool.dimensions(), Dimensions::new(640, 480)?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(context: &Arc<GpuContext>, dimensions: Dimensions) -> Result<Self, GpuError> {
        context.dma_buf_export().ok_or(GpuError::NoDmaBufExport)?;
        Ok(Self {
            context: Arc::clone(context),
            dimensions,
            buffers: Vec::new(),
            handover: Submission::record(context, |_, _| {})?,
        })
    }

    /// The dimensions of the depth maps that the buffers contain.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthBufferPool, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let pool = DepthBufferPool::new(&context, Dimensions::new(64, 48)?)?;
    /// assert_eq!(pool.dimensions(), Dimensions::new(64, 48)?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// Hands a buffer that no depth map uses to the other API, which can
    /// write it until [`DepthBufferPool::take_back`]. Returns `None` when
    /// every buffer is in use and the pool has as many as it allows.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Vulkan`] when a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthBufferPool, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let mut pool = DepthBufferPool::new(&context, Dimensions::new(640, 480)?)?;
    /// let buffer = pool.lend()?.ok_or("every buffer is in use")?;
    /// pool.take_back(&buffer)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn lend(&mut self) -> Result<Option<Arc<DepthBuffer>>, GpuError> {
        // Only this pool makes new references to a buffer, so a buffer with
        // one reference stays free until this call returns it.
        let free = self
            .buffers
            .iter()
            .find(|buffer| Arc::strong_count(buffer) == 1)
            .cloned();
        let buffer = match free {
            Some(buffer) => buffer,
            None if self.buffers.len() < Self::LIMIT => {
                let buffer = Arc::new(DepthBuffer::new(&self.context, self.dimensions)?);
                self.buffers.push(Arc::clone(&buffer));
                buffer
            }
            None => return Ok(None),
        };
        self.hand_over(&buffer, Handover::Lend)?;
        Ok(Some(buffer))
    }

    /// Takes `buffer` back from the other API, which has finished writing
    /// it, so the passes of this crate can read it.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Vulkan`] when a Vulkan call fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthBufferPool, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let mut pool = DepthBufferPool::new(&context, Dimensions::new(640, 480)?)?;
    /// let buffer = pool.lend()?.ok_or("every buffer is in use")?;
    /// pool.take_back(&buffer)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn take_back(&mut self, buffer: &DepthBuffer) -> Result<(), GpuError> {
        self.hand_over(buffer, Handover::TakeBack)
    }

    /// Transfers `buffer` between the device's queue family and the other
    /// API, and waits for the transfer.
    fn hand_over(&mut self, buffer: &DepthBuffer, handover: Handover) -> Result<(), GpuError> {
        let family = self.context.queue_family();
        let (barrier, source_stage, destination_stage) = match handover {
            Handover::Lend => (
                vk::BufferMemoryBarrier::default()
                    .src_queue_family_index(family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL),
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            ),
            Handover::TakeBack => (
                vk::BufferMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(family),
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            ),
        };
        let barriers = [barrier.buffer(buffer.buffer()).size(vk::WHOLE_SIZE)];
        self.handover.record_and_run(|device, command_buffer| {
            // SAFETY: the command buffer is recording, and the caller keeps
            // the buffer until `record_and_run` has waited for the
            // submission.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    source_stage,
                    destination_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barriers,
                    &[],
                );
            }
        })
    }
}
