// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::{DeviceFrame, Dimensions};

#[cfg(target_os = "linux")]
use crate::ExportedMemory;
use crate::{
    Frame, FrameLayout, GpuContext, GpuError, GpuFrame, MemoryPurpose,
    frame::{chroma_dimensions, luma_len},
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::{COLOR, DeviceImage, HostBuffer},
};

const NV12_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/preprocess.spv"));
const PACKED_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/preprocess_packed.spv"));
const WORKGROUP: u32 = 8;

/// Converts frames to the depth model's input tensor on the GPU: planar RGB
/// (NCHW) in `[0, 1]`. Where the tensor is smaller than the frame, each value
/// is the mean of the pixels that it covers, and where it is larger, the two
/// nearest pixels are interpolated. It produces the same tensor as the CPU
/// path in `dp2-depth`, apart from float rounding.
///
/// The pass is built for one frame layout, one input size and one tensor
/// size. The tensor stays in host-visible memory, so ONNX Runtime can read
/// it as a CPU tensor without a copy.
pub struct Preprocessor {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    planes: Vec<Plane>,
    upload: HostBuffer,
    _sizes: HostBuffer,
    tensor: TensorMemory,
    context: Arc<GpuContext>,
    layout: FrameLayout,
    input: Dimensions,
    target: Dimensions,
}

/// Where the pass writes the tensor.
enum TensorMemory {
    /// Host-visible memory, which the CPU reads quickly.
    Host(HostBuffer),
    /// Memory exported as a DMA-BUF, which another API on the device reads.
    #[cfg(target_os = "linux")]
    Exported(ExportedMemory),
}

impl TensorMemory {
    fn buffer(&self) -> vk::Buffer {
        match self {
            Self::Host(buffer) => buffer.buffer,
            #[cfg(target_os = "linux")]
            Self::Exported(memory) => memory.buffer(),
        }
    }

    fn floats(&self) -> &[f32] {
        match self {
            Self::Host(buffer) => buffer.floats(),
            #[cfg(target_os = "linux")]
            Self::Exported(memory) => memory.floats(),
        }
    }

    const fn is_exported(&self) -> bool {
        match self {
            Self::Host(_) => false,
            #[cfg(target_os = "linux")]
            Self::Exported(_) => true,
        }
    }
}

/// Where the planes' bytes come from in a submission.
#[derive(Clone, Copy)]
enum PlaneSource {
    /// The pass's upload buffer, at each plane's upload offset.
    Upload(vk::Buffer),
    /// A frame's buffer on the GPU, at each plane's offset in the frame.
    Frame(vk::Buffer),
}

/// One image that the shader reads, and where its bytes come from.
struct Plane {
    image: DeviceImage,
    extent: vk::Extent2D,
    /// The plane's bytes in a frame.
    source: std::ops::Range<usize>,
    /// Where the plane's bytes go in the upload buffer.
    offset: usize,
}

impl Preprocessor {
    /// Builds the pass for frames of `input` laid out as `layout`, and a
    /// tensor of `target`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if the device cannot create the buffers, images
    /// or pipeline.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{FrameLayout, GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let input = Dimensions::new(1280, 720)?;
    /// let _pass = Preprocessor::new(
    ///     &context,
    ///     FrameLayout::Nv12,
    ///     input,
    ///     Dimensions::new(512, 512)?,
    /// )?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        input: Dimensions,
        target: Dimensions,
    ) -> Result<Self, GpuError> {
        let tensor_len = target.pixel_count() * 3 * size_of::<f32>();
        let tensor = TensorMemory::Host(HostBuffer::new(
            context,
            tensor_len,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?);
        Self::build(context, layout, input, target, tensor)
    }

    /// Builds the pass as [`Preprocessor::new`] does, with the tensor in memory
    /// that the device exports as a DMA-BUF, so another API on the device,
    /// such as an inference runtime, reads it without a copy. Each submission
    /// takes the buffer from other APIs before it writes the tensor and hands
    /// it back afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::NoDmaBufExport`] if the device cannot export the
    /// memory, and [`GpuError`] as [`Preprocessor::new`] does.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{FrameLayout, GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(640, 480)?;
    /// let pass = Preprocessor::new_exported(&context, FrameLayout::Rgba8, size, size)?;
    /// assert!(pass.exported_tensor().is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(target_os = "linux")]
    pub fn new_exported(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        input: Dimensions,
        target: Dimensions,
    ) -> Result<Self, GpuError> {
        let tensor_len = target.pixel_count() * 3 * size_of::<f32>();
        let tensor = TensorMemory::Exported(ExportedMemory::new(context, tensor_len)?);
        Self::build(context, layout, input, target, tensor)
    }

    /// The memory that contains the tensor, when the pass exports it as a
    /// DMA-BUF.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{FrameLayout, GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(2, 2)?;
    /// let pass = Preprocessor::new(&context, FrameLayout::Rgba8, size, size)?;
    /// assert!(pass.exported_tensor().is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(target_os = "linux")]
    #[must_use]
    pub const fn exported_tensor(&self) -> Option<&ExportedMemory> {
        match &self.tensor {
            TensorMemory::Exported(memory) => Some(memory),
            TensorMemory::Host(_) => None,
        }
    }

    fn build(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        input: Dimensions,
        target: Dimensions,
        tensor: TensorMemory,
    ) -> Result<Self, GpuError> {
        let planes = planes(context, layout, input)?;
        let upload_len = planes
            .iter()
            .map(|plane| plane.offset + plane.source.len())
            .max()
            .unwrap_or_default();
        let upload = HostBuffer::new(
            context,
            upload_len,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryPurpose::Upload,
        )?;
        let mut sizes = HostBuffer::new(
            context,
            4 * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let size_words = [
            input.width(),
            input.height(),
            target.width(),
            target.height(),
        ];
        let size_bytes: Vec<u8> = size_words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        sizes.write(0, &size_bytes);

        let mut bindings: Vec<Binding> = planes
            .iter()
            .map(|plane| Binding::SampledImage(plane.image.view))
            .collect();
        bindings.push(Binding::Storage(tensor.buffer()));
        bindings.push(Binding::Uniform(sizes.buffer));
        let descriptors = DescriptorSet::new(context, &bindings)?;
        let shader = match layout {
            FrameLayout::Nv12 => NV12_SHADER,
            FrameLayout::Rgba8 | FrameLayout::Bgra8 => PACKED_SHADER,
        };
        let pipeline = Pipeline::new(context, &descriptors, shader)?;
        let submission = Submission::record(context, |_, _| {})?;

        Ok(Self {
            submission,
            pipeline,
            descriptors,
            planes,
            upload,
            _sizes: sizes,
            tensor,
            context: Arc::clone(context),
            layout,
            input,
            target,
        })
    }

    /// Converts `frame` and returns the tensor: three planes of `target`
    /// size, red, then green, then blue.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`] or [`GpuError::WrongDimensions`] if
    /// `frame` is not the kind of frame that the pass was built for, and
    /// [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{Frame, FrameLayout, GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(2, 2)?;
    /// let mut pass = Preprocessor::new(&context, FrameLayout::Nv12, size, size)?;
    /// let frame = Frame::new(FrameLayout::Nv12, size, &[235, 235, 235, 235, 128, 128])?;
    /// assert_eq!(pass.run(&frame)?.len(), 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(&mut self, frame: &Frame<'_>) -> Result<&[f32], GpuError> {
        if frame.layout() != self.layout {
            return Err(GpuError::WrongLayout {
                expected: self.layout,
                actual: frame.layout(),
            });
        }
        if frame.dimensions() != self.input {
            return Err(GpuError::WrongDimensions {
                expected: self.input,
                actual: frame.dimensions(),
            });
        }
        for plane in &self.planes {
            self.upload
                .write(plane.offset, &frame.bytes()[plane.source.clone()]);
        }
        self.submit(PlaneSource::Upload(self.upload.buffer))
    }

    /// Converts `frame`, which is already on the GPU, without copying it
    /// through host memory, and returns the tensor as [`Preprocessor::run`]
    /// does.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`] or [`GpuError::WrongDimensions`] if
    /// `frame` is not the kind of frame that the pass was built for,
    /// [`GpuError::OtherDevice`] if it belongs to another device, and
    /// [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{CaptureFormat, CapturedFrame, Dimensions, FrameImporter};
    /// use dp2_gpu::{FrameLayout, GpuFrame, GpuImporter, GpuPolicy, LazyGpuContext, Preprocessor};
    ///
    /// let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    /// let size = Dimensions::new(2, 1)?;
    /// let raw = [1, 2, 3, 4, 5, 6];
    /// let frame = GpuImporter::new(Arc::clone(&lazy)).import(&CapturedFrame::new(
    ///     size,
    ///     CaptureFormat::Rgb,
    ///     &raw,
    ///     0,
    ///     0,
    ///     1,
    /// ))?;
    /// let gpu = frame
    ///     .device()
    ///     .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
    ///     .ok_or("the frame is not on the GPU")?;
    /// let context = lazy.get().ok_or("no Vulkan device")?;
    /// let mut pass = Preprocessor::new(context, FrameLayout::Rgba8, size, size)?;
    /// assert_eq!(pass.run_gpu_frame(gpu)?.len(), 6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run_gpu_frame(&mut self, frame: &GpuFrame) -> Result<&[f32], GpuError> {
        if frame.layout() != self.layout {
            return Err(GpuError::WrongLayout {
                expected: self.layout,
                actual: frame.layout(),
            });
        }
        if frame.dimensions() != self.input {
            return Err(GpuError::WrongDimensions {
                expected: self.input,
                actual: frame.dimensions(),
            });
        }
        if !frame.is_on(&self.context) {
            return Err(GpuError::OtherDevice);
        }
        self.submit(PlaneSource::Frame(frame.buffer()))
    }

    /// Records the copies from `source`, the conversion and the barrier for
    /// the host, then submits them and waits. An exported tensor is taken
    /// from other APIs first and handed back last.
    fn submit(&mut self, source: PlaneSource) -> Result<&[f32], GpuError> {
        let (planes, pipeline, descriptors) = (&self.planes, &self.pipeline, &self.descriptors);
        let (tensor, target) = (self.tensor.buffer(), self.target);
        let external = self
            .tensor
            .is_exported()
            .then(|| self.context.queue_family());
        self.submission.record_and_run(|device, command_buffer| {
            if let Some(family) = external {
                record_external_transfer(device, command_buffer, tensor, External::Acquire(family));
            }
            record_uploads(device, command_buffer, source, planes);
            pipeline.record_dispatch(
                device,
                command_buffer,
                descriptors,
                [
                    target.width().div_ceil(WORKGROUP),
                    target.height().div_ceil(WORKGROUP),
                    1,
                ],
            );
            let to_host = [buffer_barrier(
                tensor,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::HOST_READ,
            )];
            // SAFETY: the command buffer is recording, and the tensor lives
            // as long as the pass.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &to_host,
                    &[],
                );
            }
            if let Some(family) = external {
                record_external_transfer(device, command_buffer, tensor, External::Release(family));
            }
        })?;
        Ok(self.tensor.floats())
    }
}

/// A transfer of the exported tensor between the device's queue family and
/// `VK_QUEUE_FAMILY_EXTERNAL`, which Vulkan uses for other APIs on the same
/// device.
#[derive(Clone, Copy)]
enum External {
    /// The queue family takes the tensor before the shader writes it.
    Acquire(u32),
    /// The queue family hands the written tensor to other APIs.
    Release(u32),
}

/// Records the barrier for `transfer` of `buffer` in a call of its own,
/// because a call that includes the host stage cannot transfer ownership.
fn record_external_transfer(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    transfer: External,
) {
    let (barrier, src_stage, dst_stage) = match transfer {
        External::Acquire(family) => (
            vk::BufferMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(family),
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        ),
        External::Release(family) => (
            vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(family)
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL),
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        ),
    };
    let barriers = [barrier.buffer(buffer).size(vk::WHOLE_SIZE)];
    // SAFETY: the command buffer is recording, and the tensor lives as long
    // as the pass, which waits for its submission.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &barriers,
            &[],
        );
    }
}

impl Preprocessor {
    /// The tensor from the last call to [`Preprocessor::run`], or zeros if
    /// the pass has not run yet.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{FrameLayout, GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(2, 2)?;
    /// let pass = Preprocessor::new(&context, FrameLayout::Rgba8, size, size)?;
    /// assert_eq!(pass.tensor().len(), 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn tensor(&self) -> &[f32] {
        self.tensor.floats()
    }
}

/// The images for a frame of `input` laid out as `layout`.
fn planes(
    context: &Arc<GpuContext>,
    layout: FrameLayout,
    input: Dimensions,
) -> Result<Vec<Plane>, GpuError> {
    let full = extent(input.width(), input.height());
    let plane = |format, extent: vk::Extent2D, source: std::ops::Range<usize>, offset| {
        Ok::<_, GpuError>(Plane {
            image: DeviceImage::new(context, format, extent)?,
            extent,
            source,
            offset,
        })
    };
    match layout {
        FrameLayout::Nv12 => {
            let (chroma_width, chroma_height) = chroma_dimensions(input);
            let luma = luma_len(input);
            Ok(vec![
                plane(vk::Format::R8_UNORM, full, 0..luma, 0)?,
                plane(
                    vk::Format::R8G8_UNORM,
                    extent(chroma_width, chroma_height),
                    luma..layout.byte_len(input),
                    luma.next_multiple_of(4),
                )?,
            ])
        }
        FrameLayout::Rgba8 => Ok(vec![plane(
            vk::Format::R8G8B8A8_UNORM,
            full,
            0..layout.byte_len(input),
            0,
        )?]),
        FrameLayout::Bgra8 => Ok(vec![plane(
            vk::Format::B8G8R8A8_UNORM,
            full,
            0..layout.byte_len(input),
            0,
        )?]),
    }
}

fn extent(width: u32, height: u32) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

/// Records the copies of the planes from `source` into their images
/// and makes the images readable by the shader.
fn record_uploads(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    source: PlaneSource,
    planes: &[Plane],
) {
    let to_transfer: Vec<_> = planes
        .iter()
        .map(|plane| {
            image_barrier(
                plane.image.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        })
        .collect();
    let to_shader: Vec<_> = planes
        .iter()
        .map(|plane| {
            image_barrier(
                plane.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
        })
        .collect();

    // SAFETY: the command buffer is recording, and the buffer and images
    // live as long as the pass.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_transfer,
        );
        for plane in planes {
            let (buffer, offset) = match source {
                PlaneSource::Upload(buffer) => (buffer, plane.offset),
                PlaneSource::Frame(buffer) => (buffer, plane.source.start),
            };
            device.cmd_copy_buffer_to_image(
                command_buffer,
                buffer,
                plane.image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &plane_copy(offset, plane.extent.width, plane.extent.height),
            );
        }
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_shader,
        );
    }
}

fn plane_copy(offset: usize, width: u32, height: u32) -> [vk::BufferImageCopy; 1] {
    [vk::BufferImageCopy::default()
        .buffer_offset(offset as vk::DeviceSize)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })]
}

fn image_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(COLOR)
}
