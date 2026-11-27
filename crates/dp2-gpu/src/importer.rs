// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use ash::vk;
use dp2_core::{
    CaptureFormat, CapturedFrame, CapturedPixels, CpuImporter, Dimensions, ErrorCause, FrameImport,
    FrameImporter, HardwareDecodeError, HardwareJpegDecoder, ImportError, VideoFrame, YuvMatrix,
};
use tracing::{debug, info, warn};

use crate::{
    GpuContext, GpuError, LazyGpuContext, MemoryPurpose,
    dma_buf::{ImportedDmaBuf, MappedDmaBuf, inode, size as dma_buf_size},
    gpu_frame::{FRAME_READERS, FramePool, GpuFrame, frame_barrier},
    pass::{Binding, DescriptorSet, Pipeline, Submission},
    resources::HostBuffer,
};

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/convert.spv"));
const WORKGROUP: usize = 64;
/// The binding of the source buffer: the upload buffer or an imported
/// DMA-BUF.
const SOURCE_BINDING: u32 = 0;
/// The binding of the output buffer, which changes for each frame.
const OUTPUT_BINDING: u32 = 2;
/// The size of the shader's `Settings` uniform: seven words, padded to a
/// multiple of 16 bytes.
const SETTINGS_LEN: usize = 32;

/// Imports captured buffers into RGBA frames on the GPU, and imports them on
/// the CPU when the machine has no GPU or the GPU fails. It reads mapped
/// buffers and, when the device can import them, linear DMA-BUFs.
pub struct GpuImporter {
    context: Arc<LazyGpuContext>,
    pass: Mutex<PassState>,
    jpeg_decoder: Option<Arc<dyn HardwareJpegDecoder>>,
    /// Whether the hardware decoder has failed, so frames are decoded on the
    /// CPU from then on.
    hardware_jpeg_failed: AtomicBool,
}

/// The conversion pass for the most recent kind of buffer.
enum PassState {
    Unbuilt,
    Built(Box<ConvertPass>),
    /// The GPU failed, so buffers are imported on the CPU from then on.
    Failed,
}

impl GpuImporter {
    /// An importer that converts buffers on the GPU of `context`, which
    /// opens when the first buffer arrives.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::{GpuImporter, LazyGpuContext};
    ///
    /// let _importer = GpuImporter::new(LazyGpuContext::shared());
    /// ```
    #[must_use]
    pub const fn new(context: Arc<LazyGpuContext>) -> Self {
        Self {
            context,
            pass: Mutex::new(PassState::Unbuilt),
            jpeg_decoder: None,
            hardware_jpeg_failed: AtomicBool::new(false),
        }
    }

    /// Decodes Motion JPEG frames with `decoder` and converts its output on
    /// the GPU. Frames that the decoder does not decode are decoded on the
    /// CPU, and so is every frame after the decoder fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{DecodedJpeg, Dimensions, ErrorCause, HardwareDecodeError, HardwareJpegDecoder};
    /// use dp2_gpu::{GpuImporter, LazyGpuContext};
    ///
    /// struct NoDecoder;
    ///
    /// impl HardwareJpegDecoder for NoDecoder {
    ///     fn decode(
    ///         &self,
    ///         _jpeg: &[u8],
    ///         _dimensions: Dimensions,
    ///     ) -> Result<DecodedJpeg, HardwareDecodeError> {
    ///         Err(HardwareDecodeError::Failed(ErrorCause::new(
    ///             std::io::Error::other("no hardware"),
    ///         )))
    ///     }
    /// }
    ///
    /// let _importer =
    ///     GpuImporter::new(LazyGpuContext::shared()).with_jpeg_decoder(Arc::new(NoDecoder));
    /// ```
    #[must_use]
    pub fn with_jpeg_decoder(mut self, decoder: Arc<dyn HardwareJpegDecoder>) -> Self {
        self.jpeg_decoder = Some(decoder);
        self
    }

    /// Decodes the JPEG `frame`, of `len` bytes, with the hardware decoder
    /// and converts the result on the GPU. Returns `None` when there is no
    /// decoder or GPU, or when either does not take the frame.
    fn decode_in_hardware(&self, frame: &CapturedFrame<'_>, len: usize) -> Option<VideoFrame> {
        let decoder = self.jpeg_decoder.as_ref()?;
        if self.hardware_jpeg_failed.load(Ordering::Relaxed) || !self.accepts_dma_buf() {
            return None;
        }
        let decode = |jpeg: &[u8]| decoder.decode(jpeg, frame.dimensions());
        let image = match with_bytes(frame, len, decode) {
            Ok(Ok(image)) => image,
            Ok(Err(HardwareDecodeError::Unsupported(err))) => {
                debug!(error = %err, "decoding a JPEG frame on the CPU");
                return None;
            }
            Ok(Err(HardwareDecodeError::Failed(err))) => {
                warn!(error = %err, "decoding JPEG frames on the CPU, because the hardware decoder failed");
                self.hardware_jpeg_failed.store(true, Ordering::Relaxed);
                return None;
            }
            Err(err) => {
                debug!(error = %err, "could not map a JPEG frame for the hardware decoder");
                return None;
            }
        };
        let captured = image.frame(frame.timestamp_ns(), frame.sequence());
        let decoded_len = captured
            .used_len()
            .and_then(|decoded_len| check_dma_buf(&captured, decoded_len).map(|()| decoded_len));
        match decoded_len {
            Ok(decoded_len) => self.convert(&captured, decoded_len, YuvEncoding::Full601),
            Err(err) => {
                warn!(error = %err, "decoding JPEG frames on the CPU, because the hardware decoder's output is too small");
                self.hardware_jpeg_failed.store(true, Ordering::Relaxed);
                None
            }
        }
    }

    /// Converts `frame`, whose format and size use `len` bytes and whose YUV
    /// samples use `encoding`, on the GPU, building a pass when the buffer's
    /// format or size changed. Returns `None` when the GPU is unavailable or
    /// has failed before.
    fn import_on_gpu(
        &self,
        frame: &CapturedFrame<'_>,
        len: usize,
        encoding: YuvEncoding,
    ) -> Result<Option<GpuFrame>, GpuError> {
        let mut state = self.pass.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*state, PassState::Failed) {
            return Ok(None);
        }
        let Some(context) = self.context.get() else {
            return Ok(None);
        };
        let reusable = matches!(&*state, PassState::Built(pass) if pass.accepts(frame));
        if !reusable {
            *state = PassState::Built(Box::new(ConvertPass::new(context, frame, len)?));
        }
        let PassState::Built(pass) = &mut *state else {
            return Ok(None);
        };
        pass.run(frame.source(), len, encoding).map(Some)
    }

    /// Converts `frame`, whose format and size use `len` bytes and whose YUV
    /// samples use `encoding`, on the GPU. Returns `None` when the GPU is
    /// unavailable or fails, and imports on the CPU from the first failure
    /// onwards.
    fn convert(
        &self,
        frame: &CapturedFrame<'_>,
        len: usize,
        encoding: YuvEncoding,
    ) -> Option<VideoFrame> {
        match self.import_on_gpu(frame, len, encoding) {
            Ok(converted) => converted.map(|converted| {
                VideoFrame::on_device(Arc::new(converted), frame.timestamp_ns(), frame.sequence())
            }),
            Err(err) => {
                warn!(error = %err, "importing camera frames on the CPU, because the GPU failed");
                *self.pass.lock().unwrap_or_else(PoisonError::into_inner) = PassState::Failed;
                None
            }
        }
    }

    /// Uploads `decoded`, a frame that the CPU decoded into packed RGBA, to
    /// the GPU. Returns `decoded` itself when the GPU cannot take it.
    fn upload(&self, decoded: VideoFrame) -> VideoFrame {
        let uploaded = decoded.data().ok().and_then(|rgba| {
            let packed = CapturedFrame::new(
                decoded.dimensions(),
                CaptureFormat::Rgba,
                rgba,
                0,
                decoded.timestamp_ns(),
                decoded.sequence(),
            );
            self.convert(&packed, rgba.len(), YuvEncoding::Limited601)
        });
        uploaded.unwrap_or(decoded)
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum YuvEncoding {
    Limited601 = 0,
    Full601 = 1,
    Limited709 = 2,
}

impl From<YuvMatrix> for YuvEncoding {
    fn from(matrix: YuvMatrix) -> Self {
        match matrix {
            YuvMatrix::Bt601 => Self::Limited601,
            YuvMatrix::Bt709 => Self::Limited709,
        }
    }
}

/// Checks that the DMA-BUF of `frame`, if it has one, has the `len` bytes
/// from the frame's offset that its format and size use. The producer
/// reports the offset and length, so check them against the DMA-BUF itself
/// before the GPU or the CPU reads it.
fn check_dma_buf(frame: &CapturedFrame<'_>, len: usize) -> Result<(), ImportError> {
    let CapturedPixels::DmaBuf(plane) = frame.source() else {
        return Ok(());
    };
    let size = dma_buf_size(plane.fd()).map_err(|err| ImportError::DmaBuf(ErrorCause::new(err)))?;
    let available = usize::try_from(size)
        .unwrap_or(usize::MAX)
        .saturating_sub(plane.offset());
    if available < len {
        return Err(ImportError::BufferTooSmall {
            format: frame.format(),
            actual: available,
            required: len,
        });
    }
    Ok(())
}

/// Calls `read` with the `len` bytes of `frame`, mapping the frame first when
/// it is a DMA-BUF.
fn with_bytes<T>(
    frame: &CapturedFrame<'_>,
    len: usize,
    read: impl FnOnce(&[u8]) -> T,
) -> Result<T, ImportError> {
    let plane = match frame.source() {
        CapturedPixels::Mapped(data) => return Ok(read(&data[..len])),
        CapturedPixels::DmaBuf(plane) => plane,
    };
    let mapped = MappedDmaBuf::new(plane.fd(), plane.offset() + len)
        .map_err(|err| ImportError::DmaBuf(ErrorCause::new(err)))?;
    Ok(read(&mapped.bytes()[plane.offset()..plane.offset() + len]))
}

/// Imports `frame`, whose format and size use `len` bytes, on the CPU, mapping
/// it first when it is a DMA-BUF.
fn import_on_cpu(frame: &CapturedFrame<'_>, len: usize) -> Result<VideoFrame, ImportError> {
    if matches!(frame.source(), CapturedPixels::Mapped(_)) {
        return CpuImporter.import(frame);
    }
    with_bytes(frame, len, |bytes| {
        CpuImporter.import(&CapturedFrame::new(
            frame.dimensions(),
            frame.format(),
            bytes,
            frame.stride(),
            frame.timestamp_ns(),
            frame.sequence(),
        ))
    })?
}

impl FrameImporter for GpuImporter {
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
        let len = frame.used_len()?;
        check_dma_buf(frame, len)?;
        if frame.format() == CaptureFormat::Mjpeg {
            if let Some(converted) = self.decode_in_hardware(frame, len) {
                return Ok(converted);
            }
            let decoded = import_on_cpu(frame, len)?;
            return Ok(self.upload(decoded));
        }
        match self.convert(frame, len, frame.yuv_matrix().into()) {
            Some(converted) => Ok(converted),
            None => import_on_cpu(frame, len),
        }
    }

    fn prepare_import(
        self: Arc<Self>,
        frame: &CapturedFrame<'_>,
    ) -> Result<FrameImport, ImportError> {
        if frame.format() != CaptureFormat::Mjpeg {
            return self.import(frame).map(FrameImport::Ready);
        }

        let len = frame.used_len()?;
        check_dma_buf(frame, len)?;
        if let Some(converted) = self.decode_in_hardware(frame, len) {
            return Ok(FrameImport::Ready(converted));
        }

        let bytes = with_bytes(frame, len, <[u8]>::to_vec)?;
        let (dimensions, timestamp, sequence) =
            (frame.dimensions(), frame.timestamp_ns(), frame.sequence());
        Ok(FrameImport::Deferred(Box::new(move || {
            let captured = CapturedFrame::new(
                dimensions,
                CaptureFormat::Mjpeg,
                &bytes,
                0,
                timestamp,
                sequence,
            );
            let decoded = CpuImporter.import(&captured)?;
            Ok(self.upload(decoded))
        })))
    }

    fn accepts_dma_buf(&self) -> bool {
        self.context
            .get()
            .is_some_and(|context| context.external_memory().is_some())
    }
}

/// The most DMA-BUFs that a pass keeps imported. A camera has a few
/// buffers, so more imports than this mean that the buffers changed.
const MAX_IMPORTS: usize = 32;

/// Converts buffers of one format and size into RGBA frames.
struct ConvertPass {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    upload: HostBuffer,
    settings: HostBuffer,
    /// The camera's DMA-BUFs, imported once each and found by inode.
    imports: HashMap<u64, ImportedDmaBuf>,
    frames: FramePool,
    context: Arc<GpuContext>,
    format: CaptureFormat,
    /// The shader's code for the format.
    format_code: u32,
    dimensions: Dimensions,
    stride: usize,
    chroma_stride: usize,
}

impl ConvertPass {
    /// Builds the pass for buffers like `frame`, whose format and size use
    /// `len` bytes.
    fn new(
        context: &Arc<GpuContext>,
        frame: &CapturedFrame<'_>,
        len: usize,
    ) -> Result<Self, GpuError> {
        let format_code =
            format_code(frame.format()).ok_or(GpuError::UnsupportedCapture(frame.format()))?;
        let upload = HostBuffer::new(
            context,
            len.next_multiple_of(4).max(4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let settings = HostBuffer::new(
            context,
            SETTINGS_LEN,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let dimensions = frame.dimensions();
        let frames = FramePool::new(context, dimensions);
        let first = frames.take()?;
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(upload.buffer),
                Binding::Uniform(settings.buffer),
                Binding::Storage(first.buffer()),
            ],
        )?;
        let pipeline = Pipeline::new(context, &descriptors, SHADER)?;
        Ok(Self {
            submission: Submission::record(context, |_, _| {})?,
            pipeline,
            descriptors,
            upload,
            settings,
            imports: HashMap::new(),
            frames,
            context: Arc::clone(context),
            format: frame.format(),
            format_code,
            dimensions,
            stride: frame.row_stride(),
            chroma_stride: frame.chroma_stride(),
        })
    }

    /// Whether this pass converts buffers like `frame`.
    fn accepts(&self, frame: &CapturedFrame<'_>) -> bool {
        frame.format() == self.format
            && frame.dimensions() == self.dimensions
            && frame.row_stride() == self.stride
            && frame.chroma_stride() == self.chroma_stride
    }

    /// The buffer that contains a frame from `source`, the frame's offset in
    /// it, and whether another queue family owns it. Mapped bytes go through
    /// the upload buffer, and a DMA-BUF is imported when it first arrives.
    fn bind_source(
        &mut self,
        source: CapturedPixels<'_>,
        len: usize,
    ) -> Result<(vk::Buffer, usize, bool), GpuError> {
        match source {
            CapturedPixels::Mapped(data) => {
                self.upload.write(0, &data[..len]);
                Ok((self.upload.buffer, 0, false))
            }
            CapturedPixels::DmaBuf(plane) => {
                let inode = inode(plane.fd())?;
                if !self.imports.contains_key(&inode) {
                    if self.imports.len() >= MAX_IMPORTS {
                        self.imports.clear();
                    }
                    let imported = ImportedDmaBuf::new(&self.context, plane.fd())?;
                    info!(inode, "imported a camera DMA-BUF");
                    self.imports.insert(inode, imported);
                }
                let buffer = self
                    .imports
                    .get(&inode)
                    .map_or(vk::Buffer::null(), |imported| imported.buffer);
                Ok((buffer, plane.offset(), true))
            }
        }
    }

    /// Converts the `len` bytes of a buffer that [`ConvertPass::accepts`],
    /// whose YUV samples use `encoding`.
    fn run(
        &mut self,
        source: CapturedPixels<'_>,
        len: usize,
        encoding: YuvEncoding,
    ) -> Result<GpuFrame, GpuError> {
        let (source_buffer, offset, foreign) = self.bind_source(source, len)?;
        let words = [
            self.dimensions.width(),
            self.dimensions.height(),
            u32::try_from(self.stride).unwrap_or(u32::MAX),
            self.format_code,
            u32::try_from(offset).unwrap_or(u32::MAX),
            u32::try_from(self.chroma_stride).unwrap_or(u32::MAX),
            encoding as u32,
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.settings.write(0, &bytes);
        let output = self.frames.take()?;
        let output_buffer = output.buffer();
        // SAFETY: the previous submission has finished, the source buffer is
        // the pass's own, and the pooled buffer lives until the frame that
        // owns it drops.
        unsafe {
            let device = self.context.device();
            self.descriptors
                .set_storage(device, SOURCE_BINDING, source_buffer);
            self.descriptors
                .set_storage(device, OUTPUT_BINDING, output_buffer);
        }
        let groups = [
            u32::try_from(self.dimensions.pixel_count().div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
            1,
            1,
        ];
        let (pipeline, descriptors) = (&self.pipeline, &self.descriptors);
        let family = self.context.queue_family();
        self.submission.record_and_run(|device, command_buffer| {
            if foreign {
                record_ownership(
                    device,
                    command_buffer,
                    source_buffer,
                    Ownership::Acquire(family),
                );
            }
            pipeline.record_dispatch(device, command_buffer, descriptors, groups);
            if foreign {
                record_ownership(
                    device,
                    command_buffer,
                    source_buffer,
                    Ownership::Release(family),
                );
            }
            let to_readers = [frame_barrier(output_buffer)];
            // SAFETY: the command buffer is recording, and the buffer lives
            // until the frame drops.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    FRAME_READERS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &to_readers,
                    &[],
                );
            }
        })?;
        Ok(GpuFrame::new(output, false, self.dimensions))
    }
}

/// A transfer of a DMA-BUF between the device's queue family and the foreign
/// queue family. Vulkan uses the foreign queue family for every owner outside
/// Vulkan, such as the camera.
#[derive(Clone, Copy)]
enum Ownership {
    /// The queue family takes the buffer before the shader reads it.
    Acquire(u32),
    /// The queue family gives the buffer back after the shader read it.
    Release(u32),
}

/// Records the barrier for `transfer` of `buffer`, in a barrier call of its
/// own, because a call that includes the host stage cannot transfer
/// ownership.
fn record_ownership(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    transfer: Ownership,
) {
    let (barrier, src_stage, dst_stage) = match transfer {
        Ownership::Acquire(family) => (
            vk::BufferMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(family),
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        ),
        Ownership::Release(family) => (
            vk::BufferMemoryBarrier::default()
                .src_queue_family_index(family)
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT),
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        ),
    };
    let barriers = [barrier.buffer(buffer).size(vk::WHOLE_SIZE)];
    // SAFETY: the command buffer is recording, and the imported buffer lives
    // until the pass drops it, after the submission has finished.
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

/// The shader's code for `format`, or `None` when the shader cannot convert
/// it.
const fn format_code(format: CaptureFormat) -> Option<u32> {
    match format {
        CaptureFormat::Rgba => Some(0),
        CaptureFormat::Rgbx => Some(1),
        CaptureFormat::Bgra => Some(2),
        CaptureFormat::Bgrx => Some(3),
        CaptureFormat::Rgb => Some(4),
        CaptureFormat::Bgr => Some(5),
        CaptureFormat::Yuy2 => Some(6),
        CaptureFormat::I420 => Some(7),
        CaptureFormat::Nv12 => Some(8),
        CaptureFormat::Mjpeg => None,
    }
}
