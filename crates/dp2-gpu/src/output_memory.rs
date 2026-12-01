// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "recording the copy is a Vulkan call; the block states what it relies on"
)]

use std::{
    os::fd::BorrowedFd,
    sync::{Arc, Mutex, OnceLock, PoisonError},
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
    thumbnail::{PreparedThumbnail, Thumbnailer},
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
    fn supports_dma_buf(&self) -> bool {
        self.context
            .get()
            .is_some_and(|context| context.can_export_dma_buf() && context.can_export_fences())
    }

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

/// A write into [`ExportedMemory`] that keeps its frame and any GPU
/// resources alive until the submission finishes.
struct DeviceWrite<Resources> {
    work: GpuWork,
    _frame: VideoFrame,
    _resources: Mutex<Resources>,
}

pub(crate) struct OutputThumbnail {
    source: Dimensions,
    pass: Mutex<Thumbnailer>,
}

struct PreviewWrite {
    pack: Option<OutputWrite>,
    target: ThumbnailTarget,
    thumbnail: Arc<OutputThumbnail>,
}

enum ThumbnailTarget {
    Exported {
        buffer: vk::Buffer,
        descriptors: DescriptorSet,
    },
    Intermediate(PreparedThumbnail),
}

impl<Resources: Send> PendingWrite for DeviceWrite<Resources> {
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

impl PreviewWrite {
    fn new(
        context: &Arc<GpuContext>,
        gpu: &GpuFrame,
        target: vk::Buffer,
        format: PixelFormat,
        size: u32,
        pipeline: &OnceLock<Arc<Pipeline>>,
        thumbnail: Arc<OutputThumbnail>,
    ) -> Result<Self, GpuError> {
        let pass = thumbnail
            .pass
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if gpu.format() == format {
            let descriptors = pass.prepare_target(context, gpu.buffer(), target)?;
            drop(pass);
            return Ok(Self {
                pack: None,
                thumbnail,
                target: ThumbnailTarget::Exported {
                    buffer: target,
                    descriptors,
                },
            });
        }

        let intermediate = pass.prepare_with_new_descriptors(context, gpu.buffer())?;
        drop(pass);
        let conversion = OutputConversion::new(
            context,
            intermediate.buffer(),
            gpu.format(),
            target,
            format,
            size,
            pipeline,
        )?;
        Ok(Self {
            pack: Some(OutputWrite::Convert(conversion)),
            thumbnail,
            target: ThumbnailTarget::Intermediate(intermediate),
        })
    }

    fn record(&self, device: &ash::Device, commands: vk::CommandBuffer) {
        let pass = self
            .thumbnail
            .pass
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match &self.target {
            ThumbnailTarget::Exported {
                buffer,
                descriptors,
            } => {
                pass.record_with_descriptors(device, commands, descriptors, *buffer);
            }
            ThumbnailTarget::Intermediate(thumbnail) => {
                pass.record_prepared(device, commands, thumbnail);
            }
        }
        drop(pass);
        if let Some(pack) = &self.pack {
            pack.record(device, commands);
        }
    }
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
        source: vk::Buffer,
        source_format: PixelFormat,
        target: vk::Buffer,
        format: PixelFormat,
        size: u32,
        pipeline: &OnceLock<Arc<Pipeline>>,
    ) -> Result<Self, GpuError> {
        let packed_24bit = matches!(format, PixelFormat::Rgb8 | PixelFormat::Bgr8);
        let pixels = size / if packed_24bit { 3 } else { 4 };
        let source_is_bgra = source_format == PixelFormat::Bgra8;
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
                Binding::Storage(source),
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

impl ExportedMemory {
    fn packed_size(
        &self,
        dimensions: Dimensions,
        format: PixelFormat,
        stride: usize,
    ) -> Option<u32> {
        let packed = dimensions.width() as usize * format.bytes_per_pixel();
        let size = packed.checked_mul(dimensions.height() as usize)?;
        if stride != packed || size > self.len() {
            return None;
        }
        u32::try_from(size).ok()
    }

    fn submit_write<Resources: Send + 'static>(
        &self,
        frame: &VideoFrame,
        resources: Resources,
        record: impl FnOnce(&Resources, &ash::Device, vk::CommandBuffer),
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause> {
        let work = GpuWork::submit(self.context(), |device, command_buffer| {
            record(&resources, device, command_buffer);
        })
        .map_err(ErrorCause::new)?;
        Ok(Some(Box::new(DeviceWrite {
            work,
            _frame: frame.clone(),
            _resources: Mutex::new(resources),
        })))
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
        let Some(size) = self.packed_size(dimensions, format, stride) else {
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
                    gpu.buffer(),
                    gpu.format(),
                    target,
                    format,
                    size,
                    &self.output_pipeline,
                )
                .map_err(ErrorCause::new)?,
            )
        };
        self.submit_write(frame, output, OutputWrite::record)
    }

    fn write_preview_on_device(
        &self,
        frame: &VideoFrame,
        dimensions: Dimensions,
        format: PixelFormat,
        stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause> {
        if frame.dimensions() == dimensions {
            return self.write_on_device(frame, dimensions, format, stride);
        }

        let Some(gpu) = frame
            .device()
            .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        else {
            return Ok(None);
        };
        if !gpu.is_on(self.context()) {
            return Ok(None);
        }
        let Some(size) = self.packed_size(dimensions, format, stride) else {
            return Ok(None);
        };

        let mut cached = self
            .thumbnail
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if cached
            .as_ref()
            .is_none_or(|thumbnail| thumbnail.source != frame.dimensions())
        {
            let Some(pass) = Thumbnailer::new(self.context(), frame.dimensions(), gpu.buffer())
                .map_err(ErrorCause::new)?
            else {
                return Ok(None);
            };
            *cached = Some(Arc::new(OutputThumbnail {
                source: frame.dimensions(),
                pass: Mutex::new(pass),
            }));
        }

        let thumbnail = Arc::clone(cached.as_ref().expect("the thumbnail pass is ready"));
        drop(cached);
        let thumbnail_dimensions = thumbnail
            .pass
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dimensions();
        if thumbnail_dimensions != dimensions {
            return Ok(None);
        }
        let output = PreviewWrite::new(
            self.context(),
            gpu,
            self.buffer(),
            format,
            size,
            &self.output_pipeline,
            thumbnail,
        )
        .map_err(ErrorCause::new)?;
        self.submit_write(frame, output, PreviewWrite::record)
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
            gpu.buffer(),
            gpu.format(),
            target.buffer,
            format,
            u32::try_from(size)?,
            &pipeline,
        )?);
        Submission::record(context, |device, commands| write.record(device, commands))?.run()?;

        assert_eq!(target.bytes(), expected);
        Ok(())
    }

    #[rstest]
    #[case::rgba(PixelFormat::Rgba8)]
    #[case::bgra(PixelFormat::Bgra8)]
    #[case::rgb(PixelFormat::Rgb8)]
    #[case::bgr(PixelFormat::Bgr8)]
    #[ignore = "needs a Vulkan device"]
    fn packs_preview_like_the_pipewire_cpu_encoder(
        #[case] format: PixelFormat,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use dp2_core::PreviewWidth;

        let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
        let context = lazy.get().ok_or("no Vulkan device")?;
        let source = Dimensions::new(1280, 5)?;
        let pixels: Vec<u8> = (0..source.pixel_count())
            .flat_map(|index| {
                let [low, high, ..] = index.to_le_bytes();
                [low, high, low ^ high ^ 0x7b, 255]
            })
            .collect();
        let captured = CapturedFrame::new(source, CaptureFormat::Rgba, &pixels, 1280 * 4, 0, 0);
        let frame = GpuImporter::new(Arc::clone(&lazy)).import(&captured)?;
        let cpu_frame = VideoFrame::packed(source, PixelFormat::Rgba8, 0, 0, pixels)?;
        let gpu = frame
            .device()
            .and_then(|device| device.as_any().downcast_ref::<GpuFrame>())
            .ok_or("the importer returned a CPU frame")?;
        let dimensions = PreviewWidth::THUMBNAIL.dimensions(source)?;
        let size = dimensions.pixel_count() * format.bytes_per_pixel();
        let mut expected = vec![0; size];
        encode_spa_frame(&cpu_frame, format, dimensions, &mut expected)?;

        let target = HostBuffer::new(
            context,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?;
        let pass = Thumbnailer::new(context, source, gpu.buffer())?
            .ok_or("the frame does not need downsampling")?;
        let thumbnail = Arc::new(OutputThumbnail {
            source,
            pass: Mutex::new(pass),
        });
        let write = PreviewWrite::new(
            context,
            gpu,
            target.buffer,
            format,
            u32::try_from(size)?,
            &OnceLock::new(),
            thumbnail,
        )?;
        Submission::record(context, |device, commands| write.record(device, commands))?.run()?;

        assert_eq!(target.bytes(), expected);
        Ok(())
    }
}
