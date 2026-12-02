// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "recording the copy and rebinding descriptors use Vulkan calls"
)]

use std::{
    os::fd::BorrowedFd,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use ash::vk;
use dp2_core::{
    DeviceFrame, Dimensions, ErrorCause, OutputKind, OutputMemory, OutputMemoryAllocator,
    PendingWrite, PixelFormat, PreviewWidth, VideoFrame,
};
use tracing::warn;

use crate::{
    ExportedMemory, GpuContext, GpuError, GpuFrame, GpuWork, LazyGpuContext, MemoryPurpose,
    mapped_memfd::MappedMemfd,
    pass::{Binding, DescriptorSet, Pipeline},
    resources::HostBuffer,
    thumbnail::Thumbnailer,
};

const PACK_OUTPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pack_output.spv"));
const PIXELS_PER_WORKGROUP: u32 = 64 * 4;
const WORKGROUPS_PER_ROW: u32 = 1024;

/// An [`OutputMemoryAllocator`] that creates [`ExportedMemory`] on the shared
/// GPU, when the GPU can export DMA-BUFs and fences, and memfds that it maps
/// for the CPU.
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

/// A write into [`ExportedMemory`] that keeps its frame and any conversion
/// resources alive until the submission finishes.
struct DeviceWrite {
    // Dropping the work waits before the lease makes its buffer reusable.
    work: GpuWork,
    _frame: VideoFrame,
    _lease: OutputLease,
}

struct OutputLease(Arc<Mutex<OutputState>>);

impl Drop for OutputLease {
    fn drop(&mut self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pending = false;
    }
}

impl PendingWrite for DeviceWrite {
    fn sync_file(&mut self) -> Result<Option<BorrowedFd<'_>>, ErrorCause> {
        self.work.export_sync_file().map_err(ErrorCause::new)
    }

    fn wait(&self, timeout: Duration) -> Result<bool, ErrorCause> {
        self.work.wait(timeout).map_err(ErrorCause::new)
    }
}

enum OutputWrite<'a> {
    Copy {
        source: vk::Buffer,
        target: vk::Buffer,
        size: u32,
    },
    Convert(&'a OutputConversion),
}

impl OutputWrite<'_> {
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
                    conversion.parameters.groups(),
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

#[derive(Clone, Copy)]
struct OutputTarget {
    buffer: vk::Buffer,
    dimensions: Dimensions,
    format: PixelFormat,
    stride: u32,
    size: u32,
}

impl OutputTarget {
    fn is_packed(self) -> bool {
        self.stride as usize == self.dimensions.width() as usize * self.format.bytes_per_pixel()
    }
}

struct OutputThumbnail {
    pass: Thumbnailer,
    source: Dimensions,
    intermediate: Option<HostBuffer>,
}

impl OutputThumbnail {
    fn new(
        context: &Arc<GpuContext>,
        gpu: &GpuFrame,
        target: OutputTarget,
        packs: bool,
    ) -> Result<Option<Self>, GpuError> {
        let intermediate = packs
            .then(|| {
                HostBuffer::new(
                    context,
                    target.dimensions.pixel_count() * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    MemoryPurpose::Readback,
                )
            })
            .transpose()?;
        let destination = intermediate
            .as_ref()
            .map_or(target.buffer, |buffer| buffer.buffer);
        let Some(pass) =
            Thumbnailer::with_target(context, gpu.dimensions(), gpu.buffer(), Some(destination))?
        else {
            return Ok(None);
        };

        Ok(Some(Self {
            pass,
            source: gpu.dimensions(),
            intermediate,
        }))
    }

    fn record(&self, device: &ash::Device, commands: vk::CommandBuffer, target: vk::Buffer) {
        let destination = self
            .intermediate
            .as_ref()
            .map_or(target, |buffer| buffer.buffer);
        self.pass.record(device, commands, destination);
    }
}

struct PreparedWrite<'a> {
    target: vk::Buffer,
    thumbnail: Option<&'a OutputThumbnail>,
    output: Option<OutputWrite<'a>>,
}

impl PreparedWrite<'_> {
    fn record(&self, device: &ash::Device, commands: vk::CommandBuffer) {
        if let Some(thumbnail) = self.thumbnail {
            thumbnail.record(device, commands, self.target);
        }
        if let Some(output) = &self.output {
            output.record(device, commands);
        }
    }
}

#[derive(Default)]
pub(crate) struct OutputState {
    pending: bool,
    conversion: Option<OutputConversion>,
    thumbnail: Option<OutputThumbnail>,
}

impl OutputState {
    fn prepare(
        &mut self,
        context: &Arc<GpuContext>,
        gpu: &GpuFrame,
        target: OutputTarget,
    ) -> Result<Option<PreparedWrite<'_>>, GpuError> {
        if self.pending {
            return Err(GpuError::OutputWriteInFlight);
        }

        let rebind = |descriptors: &DescriptorSet, source| {
            // SAFETY: the state is locked and idle until the new write is
            // submitted. The frame and intermediate buffer belong to this
            // device and outlive the submission.
            unsafe { descriptors.set_storage(context.device(), 0, source) };
        };

        let packs = gpu.format() != target.format || !target.is_packed();
        let thumbnail = if gpu.dimensions() == target.dimensions {
            None
        } else {
            if target.dimensions != PreviewWidth::THUMBNAIL.dimensions(gpu.dimensions())? {
                return Ok(None);
            }
            if self.thumbnail.as_ref().is_none_or(|thumbnail| {
                thumbnail.source != gpu.dimensions() || thumbnail.intermediate.is_some() != packs
            }) {
                self.thumbnail = OutputThumbnail::new(context, gpu, target, packs)?;
            }
            let Some(thumbnail) = &self.thumbnail else {
                return Ok(None);
            };
            rebind(thumbnail.pass.descriptors(), gpu.buffer());
            Some(thumbnail)
        };

        let output = if packs {
            let source = thumbnail
                .and_then(|thumbnail| thumbnail.intermediate.as_ref())
                .map_or(gpu.buffer(), |buffer| buffer.buffer);
            let parameters = OutputParameters::new(gpu.format(), target);
            if self.conversion.is_none() {
                self.conversion = Some(OutputConversion::new(
                    context,
                    source,
                    target.buffer,
                    parameters,
                )?);
            }
            let conversion = self.conversion.as_mut().expect("the conversion is ready");
            conversion.set_parameters(parameters);
            rebind(&conversion.descriptors, source);
            Some(OutputWrite::Convert(conversion))
        } else if thumbnail.is_none() {
            Some(OutputWrite::Copy {
                source: gpu.buffer(),
                target: target.buffer,
                size: target.size,
            })
        } else {
            None
        };
        Ok(Some(PreparedWrite {
            target: target.buffer,
            thumbnail,
            output,
        }))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct OutputParameters {
    width: u32,
    rows: u32,
    stride_words: u32,
    swap_channels: bool,
    packed_24bit: bool,
}

impl OutputParameters {
    fn new(source: PixelFormat, target: OutputTarget) -> Self {
        let packed_24bit = matches!(target.format, PixelFormat::Rgb8 | PixelFormat::Bgr8);
        let source_is_bgra = source == PixelFormat::Bgra8;
        let target_is_bgr = matches!(target.format, PixelFormat::Bgra8 | PixelFormat::Bgr8);
        // Packed 24-bit rows can share a word. Process the frame as one row
        // so a single invocation writes each word.
        let (width, rows, stride) = if target.is_packed() {
            (
                target.size / if packed_24bit { 3 } else { 4 },
                1,
                target.size,
            )
        } else {
            (
                target.dimensions.width(),
                target.dimensions.height(),
                target.stride,
            )
        };
        Self {
            width,
            rows,
            stride_words: stride.div_ceil(4),
            swap_channels: source_is_bgra != target_is_bgr,
            packed_24bit,
        }
    }

    fn words(self) -> [u32; 5] {
        [
            self.width,
            self.rows,
            self.stride_words,
            u32::from(self.swap_channels),
            u32::from(self.packed_24bit),
        ]
    }

    fn groups(self) -> [u32; 3] {
        let groups = (self.width.div_ceil(4) * self.rows).div_ceil(PIXELS_PER_WORKGROUP / 4);
        [
            groups.min(WORKGROUPS_PER_ROW),
            groups.div_ceil(WORKGROUPS_PER_ROW),
            1,
        ]
    }
}

struct OutputConversion {
    pipeline: Arc<Pipeline>,
    descriptors: DescriptorSet,
    params: HostBuffer,
    parameters: OutputParameters,
}

impl OutputConversion {
    fn new(
        context: &Arc<GpuContext>,
        source: vk::Buffer,
        target: vk::Buffer,
        parameters: OutputParameters,
    ) -> Result<Self, GpuError> {
        let values = parameters.words();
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
        let pipeline = {
            let mut cached = context
                .output_pipeline
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(pipeline) = cached.as_ref() {
                Arc::clone(pipeline)
            } else {
                let pipeline = Arc::new(Pipeline::new(context, &descriptors, PACK_OUTPUT)?);
                *cached = Some(Arc::clone(&pipeline));
                pipeline
            }
        };
        Ok(Self {
            pipeline,
            descriptors,
            params,
            parameters,
        })
    }

    fn set_parameters(&mut self, parameters: OutputParameters) {
        if self.parameters != parameters {
            let bytes = parameters.words().map(u32::to_le_bytes);
            self.params.write(0, bytes.as_flattened());
            self.parameters = parameters;
        }
    }
}

impl ExportedMemory {
    fn output_target(
        &self,
        dimensions: Dimensions,
        format: PixelFormat,
        stride: usize,
    ) -> Option<OutputTarget> {
        let packed = (dimensions.width() as usize).checked_mul(format.bytes_per_pixel())?;
        let size = stride.checked_mul(dimensions.height() as usize)?;
        if stride < packed || (stride != packed && !stride.is_multiple_of(4)) || size > self.len() {
            return None;
        }
        Some(OutputTarget {
            buffer: self.buffer(),
            dimensions,
            format,
            stride: u32::try_from(stride).ok()?,
            size: u32::try_from(size).ok()?,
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
        if frame.dimensions() != dimensions {
            return Ok(None);
        }
        self.write_preview_on_device(frame, dimensions, format, stride)
    }

    fn write_preview_on_device(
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
        if !gpu.is_on(self.context()) {
            return Ok(None);
        }
        let Some(target) = self.output_target(dimensions, format, stride) else {
            return Ok(None);
        };

        let output = self.output.get_or_init(Arc::default);
        let mut state = output.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(write) = state
            .prepare(self.context(), gpu, target)
            .map_err(ErrorCause::new)?
        else {
            return Ok(None);
        };
        let work = GpuWork::submit(self.context(), |device, commands| {
            write.record(device, commands);
        })
        .map_err(ErrorCause::new)?;
        state.pending = true;
        Ok(Some(Box::new(DeviceWrite {
            work,
            _frame: frame.clone(),
            _lease: OutputLease(Arc::clone(output)),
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

    fn expected_rows(
        frame: &VideoFrame,
        format: PixelFormat,
        dimensions: Dimensions,
        stride: usize,
    ) -> Result<Vec<u8>, dp2_pipewire::PipeWireError> {
        let mut packed = vec![0; dimensions.pixel_count() * format.bytes_per_pixel()];
        let encoded = encode_spa_frame(frame, format, dimensions, &mut packed)?;
        let size = stride * dimensions.height() as usize;
        let mut expected = vec![0; size.next_multiple_of(4)];
        for (src, dst) in packed
            .chunks_exact(encoded.stride)
            .zip(expected[..size].chunks_exact_mut(stride))
        {
            dst[..src.len()].copy_from_slice(src);
        }
        Ok(expected)
    }

    #[rstest]
    #[case::bgra(PixelFormat::Bgra8, 87, 348)]
    #[case::rgb_one_pixel_tail(PixelFormat::Rgb8, 87, 261)]
    #[case::bgr_two_pixel_tail(PixelFormat::Bgr8, 86, 258)]
    #[case::bgr_three_pixel_tail(PixelFormat::Bgr8, 85, 255)]
    #[case::rgb_complete_words(PixelFormat::Rgb8, 88, 264)]
    #[case::padded_rgba(PixelFormat::Rgba8, 288, 1280)]
    #[case::padded_bgra(PixelFormat::Bgra8, 300, 1280)]
    #[case::padded_rgb(PixelFormat::Rgb8, 301, 1024)]
    #[case::padded_bgr(PixelFormat::Bgr8, 302, 1024)]
    #[case::aligned_rgba(PixelFormat::Rgba8, 640, 2560)]
    #[case::aligned_bgra(PixelFormat::Bgra8, 1280, 5120)]
    #[ignore = "needs a Vulkan device"]
    fn packs_output_like_the_pipewire_cpu_encoder(
        #[case] format: PixelFormat,
        #[case] width: u32,
        #[case] stride: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
        let context = lazy.get().ok_or("no Vulkan device")?;
        let dimensions = Dimensions::new(width, 3)?;
        let pixels: Vec<u8> = (0..dimensions.pixel_count())
            .flat_map(|index| {
                let [low, high, ..] = index.to_le_bytes();
                [low, high, low ^ high ^ 0x7b, 0x10]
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
        let size = stride * dimensions.height() as usize;
        let expected = expected_rows(&cpu_frame, format, dimensions, stride)?;

        let mut target = HostBuffer::new(
            context,
            expected.len(),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPurpose::Readback,
        )?;
        target.write(0, &vec![0; expected.len()]);
        let output = OutputTarget {
            buffer: target.buffer,
            dimensions,
            format,
            stride: u32::try_from(stride)?,
            size: u32::try_from(size)?,
        };
        let mut state = OutputState::default();
        let write = state
            .prepare(context, gpu, output)?
            .ok_or("the output cannot be written on the GPU")?;
        Submission::record(context, |device, commands| write.record(device, commands))?.run()?;

        assert_eq!(target.bytes(), expected);
        if format == PixelFormat::Rgba8 && output.is_packed() {
            assert!(state.conversion.is_none());
            return Ok(());
        }
        let conversion = state
            .conversion
            .as_ref()
            .ok_or("the conversion was not cached")?;
        let pipeline = Arc::downgrade(&conversion.pipeline);
        drop(state);
        assert!(pipeline.upgrade().is_some());
        Ok(())
    }

    #[rstest]
    #[case::rgba(PixelFormat::Rgba8, 2560)]
    #[case::bgra(PixelFormat::Bgra8, 2560)]
    #[case::rgb(PixelFormat::Rgb8, 1920)]
    #[case::bgr(PixelFormat::Bgr8, 2048)]
    #[case::padded_rgba(PixelFormat::Rgba8, 2816)]
    #[ignore = "needs a Vulkan device"]
    fn packs_preview_like_the_pipewire_cpu_encoder(
        #[case] format: PixelFormat,
        #[case] stride: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
        let context = lazy.get().ok_or("no Vulkan device")?;
        let source = Dimensions::new(1280, 5)?;
        let pixels: Vec<u8> = (0..source.pixel_count())
            .flat_map(|index| {
                let [low, high, ..] = index.to_le_bytes();
                [low, high, low ^ high ^ 0x7b, 255]
            })
            .collect();
        let dimensions = PreviewWidth::THUMBNAIL.dimensions(source)?;
        let size = stride * dimensions.height() as usize;
        let mut target = HostBuffer::new(
            context,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?;
        target.write(0, &vec![0; size]);
        let output = OutputTarget {
            buffer: target.buffer,
            dimensions,
            format,
            stride: u32::try_from(stride)?,
            size: u32::try_from(size)?,
        };
        let importer = GpuImporter::new(Arc::clone(&lazy));
        let mut state = OutputState::default();
        let import = |pixels: &[u8]| {
            importer.import(&CapturedFrame::new(
                source,
                CaptureFormat::Rgba,
                pixels,
                1280 * 4,
                0,
                0,
            ))
        };
        let (rgba, _) = pixels.as_chunks::<4>();
        let inverted: Vec<_> = rgba
            .iter()
            .flat_map(|&[r, g, b, a]| [!r, !g, !b, a])
            .collect();
        let first = import(&pixels)?;
        let second = import(&inverted)?;
        for (frame, pixels) in [(&first, pixels), (&second, inverted)] {
            let cpu_frame = VideoFrame::packed(source, PixelFormat::Rgba8, 0, 0, pixels)?;
            let gpu = frame
                .device()
                .and_then(|device| device.as_any().downcast_ref::<GpuFrame>())
                .ok_or("the importer returned a CPU frame")?;
            let expected = expected_rows(&cpu_frame, format, dimensions, stride)?;

            let write = state
                .prepare(context, gpu, output)?
                .ok_or("the preview cannot be packed on the GPU")?;
            Submission::record(context, |device, commands| write.record(device, commands))?
                .run()?;

            assert_eq!(target.bytes(), expected);
        }
        Ok(())
    }
}
