// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "recording the copy is a Vulkan call; the block states what it relies on"
)]

use std::{
    os::fd::BorrowedFd,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use ash::vk;
use dp2_core::{
    DeviceFrame, Dimensions, ErrorCause, OutputKind, OutputMemory, OutputMemoryAllocator,
    PendingWrite, PixelFormat, VideoFrame,
};
use tracing::warn;

use crate::{
    ExportedMemory, GpuContext, GpuError, GpuFrame, GpuWork, LazyGpuContext, MappedMemfd,
    MemoryPurpose,
    pass::{Binding, DescriptorSet, Pipeline},
    resources::HostBuffer,
};

const PACK_OUTPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pack_output.spv"));
const PIXELS_PER_WORKGROUP: u32 = 64 * 4;
const WORKGROUPS_PER_ROW: u32 = 1024;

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

/// A write into [`ExportedMemory`] that keeps its frame and any conversion
/// resources alive until the submission finishes.
struct DeviceWrite {
    work: GpuWork,
    _frame: VideoFrame,
    _output: OutputWrite,
}

impl PendingWrite for DeviceWrite {
    fn sync_file(&mut self) -> Result<Option<BorrowedFd<'_>>, ErrorCause> {
        self.work.export_sync_file().map_err(ErrorCause::new)
    }

    fn wait(&self, timeout: Duration) -> Result<bool, ErrorCause> {
        self.work.wait(timeout).map_err(ErrorCause::new)
    }
}

enum OutputWrite {
    Copy {
        source: vk::Buffer,
        target: vk::Buffer,
        size: u32,
    },
    Convert(OutputConversion),
}

impl OutputWrite {
    fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let (stage, access) = match self {
            Self::Copy { .. } => (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
            Self::Convert(conversion) => {
                conversion.pipeline.record_dispatch(
                    device,
                    command_buffer,
                    &conversion.descriptors,
                    conversion.groups,
                );
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                )
            }
        };
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(access)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        // SAFETY: the command buffer is recording, and the source, target
        // and conversion resources outlive the submission.
        unsafe {
            if let Self::Copy {
                source,
                target,
                size,
            } = *self
            {
                let region = vk::BufferCopy::default().size(u64::from(size));
                device.cmd_copy_buffer(command_buffer, source, target, &[region]);
            }
            device.cmd_pipeline_barrier(
                command_buffer,
                stage,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }
}

struct OutputConversion {
    pipeline: Arc<Pipeline>,
    descriptors: DescriptorSet,
    _params: Mutex<HostBuffer>,
    groups: [u32; 3],
}

impl OutputConversion {
    fn new(
        context: &Arc<GpuContext>,
        gpu: &GpuFrame,
        target: vk::Buffer,
        format: PixelFormat,
        size: u32,
        pipeline: &OnceLock<Arc<Pipeline>>,
    ) -> Result<Self, GpuError> {
        let packed_24bit = matches!(format, PixelFormat::Rgb8 | PixelFormat::Bgr8);
        let pixels = size / if packed_24bit { 3 } else { 4 };
        let source_is_bgra = gpu.format() == PixelFormat::Bgra8;
        let target_is_bgr = matches!(format, PixelFormat::Bgra8 | PixelFormat::Bgr8);
        let values = [
            pixels,
            size.div_ceil(4),
            u32::from(source_is_bgra != target_is_bgr),
            u32::from(packed_24bit),
        ];
        let mut params = HostBuffer::new(
            context,
            size_of_val(&values),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let bytes = values.map(u32::to_le_bytes);
        params.write(0, bytes.as_flattened());
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(gpu.buffer()),
                Binding::Storage(target),
                Binding::Uniform(params.buffer),
            ],
        )?;
        let pipeline = if let Some(pipeline) = pipeline.get() {
            pipeline
        } else {
            let built = Arc::new(Pipeline::new(context, &descriptors, PACK_OUTPUT)?);
            pipeline.get_or_init(|| built)
        };
        let groups = pixels.div_ceil(PIXELS_PER_WORKGROUP);
        Ok(Self {
            pipeline: Arc::clone(pipeline),
            descriptors,
            _params: Mutex::new(params),
            groups: [
                groups.min(WORKGROUPS_PER_ROW),
                groups.div_ceil(WORKGROUPS_PER_ROW),
                1,
            ],
        })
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
        dimensions: Dimensions,
        format: PixelFormat,
        stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause> {
        let Some(gpu) = frame
            .device()
            .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        else {
            return Ok(None);
        };
        if !gpu.is_on(self.context()) || gpu.dimensions() != dimensions {
            return Ok(None);
        }
        let packed = dimensions.width() as usize * format.bytes_per_pixel();
        let Some(size) = packed.checked_mul(dimensions.height() as usize) else {
            return Ok(None);
        };
        if stride != packed || size > Self::len(self) {
            return Ok(None);
        }
        let Ok(size) = u32::try_from(size) else {
            return Ok(None);
        };
        let target = self.buffer();
        let output = if gpu.format() == format {
            OutputWrite::Copy {
                source: gpu.buffer(),
                target,
                size,
            }
        } else {
            OutputWrite::Convert(
                OutputConversion::new(
                    self.context(),
                    gpu,
                    target,
                    format,
                    size,
                    &self.output_pipeline,
                )
                .map_err(ErrorCause::new)?,
            )
        };
        let work = GpuWork::submit(self.context(), |device, command_buffer| {
            output.record(device, command_buffer);
        })
        .map_err(ErrorCause::new)?;
        Ok(Some(Box::new(DeviceWrite {
            work,
            _frame: frame.clone(),
            _output: output,
        })))
    }
}

#[cfg(test)]
mod tests {
    use dp2_core::{CaptureFormat, CapturedFrame, FrameImporter};
    use dp2_pipewire::encode_spa_frame;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::{GpuImporter, GpuPolicy, pass::Submission};

    #[rstest]
    #[case::bgra(PixelFormat::Bgra8, 87)]
    #[case::rgb_one_pixel_tail(PixelFormat::Rgb8, 87)]
    #[case::bgr_two_pixel_tail(PixelFormat::Bgr8, 86)]
    #[case::bgr_three_pixel_tail(PixelFormat::Bgr8, 85)]
    #[case::rgb_complete_words(PixelFormat::Rgb8, 88)]
    #[ignore = "needs a Vulkan device"]
    fn packs_output_like_the_pipewire_cpu_encoder(
        #[case] format: PixelFormat,
        #[case] width: u32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
        let context = lazy.get().ok_or("no Vulkan device")?;
        let dimensions = Dimensions::new(width, 3)?;
        let pixels: Vec<u8> = (0..dimensions.pixel_count())
            .flat_map(|index| {
                let value = index.to_le_bytes()[0];
                [value, 0x52, value ^ 0x7b, 0x10]
            })
            .collect();
        let captured = CapturedFrame::new(
            dimensions,
            CaptureFormat::Rgba,
            &pixels,
            width as usize * 4,
            0,
            0,
        );
        let frame = GpuImporter::new(Arc::clone(&lazy)).import(&captured)?;
        let cpu_frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 0, pixels)?;
        let gpu = frame
            .device()
            .and_then(|device| device.as_any().downcast_ref::<GpuFrame>())
            .ok_or("the importer returned a CPU frame")?;
        let size = dimensions.pixel_count() * format.bytes_per_pixel();
        let mut expected = vec![0; size.next_multiple_of(4)];
        encode_spa_frame(&cpu_frame, format, dimensions, &mut expected)?;

        let target = HostBuffer::new(
            context,
            expected.len(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?;
        let pipeline = OnceLock::new();
        let write = OutputWrite::Convert(OutputConversion::new(
            context,
            gpu,
            target.buffer,
            format,
            u32::try_from(size)?,
            &pipeline,
        )?);
        Submission::record(context, |device, commands| write.record(device, commands))?.run()?;

        assert_eq!(target.bytes(), expected);
        Ok(())
    }
}
