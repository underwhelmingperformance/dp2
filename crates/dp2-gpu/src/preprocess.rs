// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use ash::vk;
use dp2_core::Dimensions;

use crate::{
    GpuContext, GpuError, MemoryPurpose, Nv12Frame,
    nv12::{chroma_dimensions, chroma_len, luma_len},
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::{COLOR, DeviceImage, HostBuffer},
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/preprocess.spv"));
const WORKGROUP: u32 = 8;

/// Converts NV12 frames to the depth model's input tensor on the GPU: planar
/// RGB (NCHW) in `[0, 1]`, resized with bilinear interpolation. It produces
/// the same tensor as the CPU path in `dp2-depth`, apart from float rounding.
///
/// The pass is built for one input size and one tensor size. The tensor
/// stays in host-visible memory, so ONNX Runtime can read it as a CPU tensor.
pub struct Preprocessor<'context> {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission<'context>,
    _pipeline: Pipeline<'context>,
    _descriptors: DescriptorSet<'context>,
    _luma: DeviceImage<'context>,
    _chroma: DeviceImage<'context>,
    upload: HostBuffer<'context>,
    _sizes: HostBuffer<'context>,
    tensor: HostBuffer<'context>,
    input: Dimensions,
    chroma_offset: usize,
}

impl<'context> Preprocessor<'context> {
    /// Builds the pass for frames of `input` and a tensor of `target`.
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
    /// use dp2_gpu::{GpuContext, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let input = Dimensions::new(1280, 720)?;
    /// let _pass = Preprocessor::new(&context, input, Dimensions::new(512, 512)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &'context GpuContext,
        input: Dimensions,
        target: Dimensions,
    ) -> Result<Self, GpuError> {
        let chroma_offset = luma_len(input).next_multiple_of(4);
        let tensor_len = target.width() as usize * target.height() as usize * 3;
        let upload = HostBuffer::new(
            context,
            chroma_offset + chroma_len(input),
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryPurpose::Upload,
        )?;
        let mut sizes = HostBuffer::new(
            context,
            4 * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let tensor = HostBuffer::new(
            context,
            tensor_len * size_of::<f32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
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

        let (chroma_width, chroma_height) = chroma_dimensions(input);
        let luma = DeviceImage::new(
            context,
            vk::Format::R8_UNORM,
            extent(input.width(), input.height()),
        )?;
        let chroma = DeviceImage::new(
            context,
            vk::Format::R8G8_UNORM,
            extent(chroma_width, chroma_height),
        )?;

        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::SampledImage(luma.view),
                Binding::SampledImage(chroma.view),
                Binding::Storage(tensor.buffer),
                Binding::Uniform(sizes.buffer),
            ],
        )?;
        let pipeline = Pipeline::new(context, &descriptors, SHADER)?;
        let uploads = Uploads {
            upload: upload.buffer,
            chroma_offset,
            luma: luma.image,
            chroma: chroma.image,
            input,
        };
        let submission = Submission::record(context, |device, command_buffer| {
            uploads.record(device, command_buffer);
            pipeline.record_dispatch(
                device,
                command_buffer,
                &descriptors,
                [
                    target.width().div_ceil(WORKGROUP),
                    target.height().div_ceil(WORKGROUP),
                    1,
                ],
            );
            let to_host = [buffer_barrier(
                tensor.buffer,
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
        })?;

        Ok(Self {
            submission,
            _pipeline: pipeline,
            _descriptors: descriptors,
            _luma: luma,
            _chroma: chroma,
            upload,
            _sizes: sizes,
            tensor,
            input,
            chroma_offset,
        })
    }

    /// Converts `frame` and returns the tensor: three planes of `target`
    /// size, red, then green, then blue.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongDimensions`] if `frame` is not the size that
    /// the pass was built for, and [`GpuError::Vulkan`] if the submission
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{GpuContext, Nv12Frame, Preprocessor};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(2, 2)?;
    /// let mut pass = Preprocessor::new(&context, size, size)?;
    /// let tensor = pass.run(&Nv12Frame::new(size, &[235, 235, 235, 235, 128, 128])?)?;
    /// assert_eq!(tensor.len(), 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(&mut self, frame: &Nv12Frame<'_>) -> Result<&[f32], GpuError> {
        if frame.dimensions() != self.input {
            return Err(GpuError::WrongDimensions {
                expected: self.input,
                actual: frame.dimensions(),
            });
        }
        self.upload.write(0, frame.luma());
        self.upload.write(self.chroma_offset, frame.chroma());
        self.submission.run()?;
        Ok(self.tensor.floats())
    }
}

fn extent(width: u32, height: u32) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

/// The copies of the planes from the upload buffer into the images.
struct Uploads {
    upload: vk::Buffer,
    chroma_offset: usize,
    luma: vk::Image,
    chroma: vk::Image,
    input: Dimensions,
}

impl Uploads {
    /// Records the copies and makes the images readable by the shader.
    fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let planes = [self.luma, self.chroma];
        let to_transfer = planes.map(|image| {
            image_barrier(
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        });
        let to_shader = planes.map(|image| {
            image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
        });
        let (chroma_width, chroma_height) = chroma_dimensions(self.input);
        let luma_copy = plane_copy(0, self.input.width(), self.input.height());
        let chroma_copy = plane_copy(self.chroma_offset, chroma_width, chroma_height);

        // SAFETY: the command buffer is recording, and every object here
        // lives as long as the pass.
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
            device.cmd_copy_buffer_to_image(
                command_buffer,
                self.upload,
                self.luma,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &luma_copy,
            );
            device.cmd_copy_buffer_to_image(
                command_buffer,
                self.upload,
                self.chroma,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &chroma_copy,
            );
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
