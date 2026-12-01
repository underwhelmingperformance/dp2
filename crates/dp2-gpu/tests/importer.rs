// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU importer against the CPU importer.

use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::{
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    sync::atomic::{AtomicUsize, Ordering},
};

use dp2_core::{
    CaptureFormat, CapturedFrame, CpuImporter, Dimensions, EffectConfig, EffectRegistry,
    FrameImport, FrameImporter, PipelineController, PixelFormat, PreviewFrame, PreviewWidth,
    SinkInfo, VideoFrame, YuvMatrix, YuvRange, downsample_preview,
};
#[cfg(target_os = "linux")]
use dp2_core::{
    DecodedJpeg, ErrorCause, HardwareDecodeError, HardwareJpegDecoder, OutputKind, OutputMemory,
    OutputMemoryAllocator,
};
#[cfg(target_os = "linux")]
use dp2_gpu::GpuOutputAllocator;
use dp2_gpu::{GpuFrame, GpuImporter, GpuPolicy, LazyGpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// Deterministic bytes for a buffer of `len` bytes.
fn bytes(len: usize) -> Vec<u8> {
    let mut state: u32 = 0x1234_5678;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state.to_be_bytes()[0]
        })
        .collect()
}

/// What the tests compare: where the pixels are, the frame's metadata, and
/// its colours.
fn summary(
    frame: &VideoFrame,
) -> Result<(bool, Dimensions, u64, u64, Vec<u8>), dp2_core::FrameError> {
    Ok((
        frame.device().is_some(),
        frame.dimensions(),
        frame.timestamp_ns(),
        frame.sequence(),
        frame.to_rgb8()?,
    ))
}

#[test]
fn software_jpeg_import_owns_the_compressed_image() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(48, 32)?;
    let importer = Arc::new(GpuImporter::new(Arc::new(LazyGpuContext::new(
        GpuPolicy::Off,
    ))));
    let (prepared, expected) = {
        let mut jpeg = Vec::new();
        jpeg_encoder::Encoder::new(&mut jpeg, 95).encode(
            &bytes(48 * 32 * 3),
            48,
            32,
            jpeg_encoder::ColorType::Rgb,
        )?;
        let captured = CapturedFrame::new(dimensions, CaptureFormat::Mjpeg, &jpeg, 0, 11, 12);
        (
            importer.prepare_import(&captured)?,
            CpuImporter.import(&captured)?,
        )
    };
    let FrameImport::Deferred(_) = &prepared else {
        panic!("software JPEG decoding must be deferred");
    };
    assert_eq!(prepared.finish()?, expected);
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn mjpeg_frames_are_decoded_and_uploaded() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(48, 32)?;
    let pixels = bytes(48 * 32 * 3);
    let mut jpeg = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpeg, 90).encode(
        &pixels,
        48,
        32,
        jpeg_encoder::ColorType::Rgb,
    )?;
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Mjpeg, &jpeg, 0, 11, 12);
    let expected = CpuImporter.import(&captured)?;

    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));
    let actual = importer.import(&captured)?;

    let mut expected_summary = summary(&expected)?;
    expected_summary.0 = true;
    let gpu = actual
        .device()
        .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        .ok_or("the uploaded JPEG is not on the GPU")?;
    assert_eq!(
        (
            summary(&actual)?,
            std::ptr::eq(actual.data()?, gpu.bytes()?)
        ),
        (expected_summary, true)
    );
    Ok(())
}

/// A hardware decoder that returns what `decode` makes and counts its calls.
#[cfg(target_os = "linux")]
struct FakeDecoder {
    decode: Box<dyn Fn() -> Result<DecodedJpeg, HardwareDecodeError> + Send + Sync>,
    calls: AtomicUsize,
}

#[cfg(target_os = "linux")]
impl HardwareJpegDecoder for FakeDecoder {
    fn decode(
        &self,
        _jpeg: &[u8],
        _dimensions: Dimensions,
    ) -> Result<DecodedJpeg, HardwareDecodeError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        (self.decode)()
    }
}

/// A buffer that the importer reads as a DMA-BUF: one that the GPU exports
/// when it can, because RADV imports only real DMA-BUFs, or a memfd, which
/// lavapipe imports and cannot export.
#[cfg(target_os = "linux")]
enum TestDmaBuf {
    Exported(Box<dyn OutputMemory>),
    Memfd(OwnedFd),
}

#[cfg(target_os = "linux")]
impl TestDmaBuf {
    fn new(
        context: &Arc<LazyGpuContext>,
        bytes: &[u8],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let allocator = GpuOutputAllocator::new(Arc::clone(context));
        if let Some(memory) = allocator.allocate(OutputKind::DmaBuf, "decoded", bytes.len()) {
            memory.write_with(&mut |mapped| mapped[..bytes.len()].copy_from_slice(bytes));
            return Ok(Self::Exported(memory));
        }
        let fd = rustix::fs::memfd_create("decoded", rustix::fs::MemfdFlags::CLOEXEC)?;
        let mut written = 0;
        while written < bytes.len() {
            written += rustix::io::write(&fd, &bytes[written..])?;
        }
        Ok(Self::Memfd(fd))
    }

    fn fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Exported(memory) => memory.fd(),
            Self::Memfd(fd) => fd.as_fd(),
        }
    }
}

/// Converts full-range YCbCr, as JPEG stores it, to RGB.
#[cfg(target_os = "linux")]
fn full_range_rgb(luma: u8, cb: u8, cr: u8) -> [u8; 3] {
    let luma = i32::from(luma) * 256;
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    [
        (luma + 359 * cr + 128) >> 8,
        (luma - 88 * cb - 183 * cr + 128) >> 8,
        (luma + 454 * cb + 128) >> 8,
    ]
    .map(|value| u8::try_from(value.clamp(0, 255)).unwrap_or(0))
}

/// The RGB pixels of a full-range frame of `format` in `raw`.
#[cfg(target_os = "linux")]
fn full_range_pixels(
    format: CaptureFormat,
    raw: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            if format == CaptureFormat::Yuy2 {
                let pair = y * stride + (x / 2) * 4;
                return full_range_rgb(raw[pair + (x % 2) * 2], raw[pair + 1], raw[pair + 3]);
            }
            let chroma = stride * height + (y / 2) * stride + (x / 2) * 2;
            full_range_rgb(raw[y * stride + x], raw[chroma], raw[chroma + 1])
        })
        .collect()
}

#[cfg(target_os = "linux")]
#[rstest]
#[case::yuy2(CaptureFormat::Yuy2, 32, 32 * 6)]
#[case::nv12(CaptureFormat::Nv12, 16, 16 * 6 * 3 / 2)]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn hardware_decoded_jpegs_are_converted_from_full_range(
    #[case] format: CaptureFormat,
    #[case] stride: usize,
    #[case] len: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(8, 6)?;
    let raw = bytes(len);
    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let dma_buf = TestDmaBuf::new(&context, &raw)?;
    let decoder = Arc::new(FakeDecoder {
        decode: Box::new(move || {
            let fd = dma_buf
                .fd()
                .try_clone_to_owned()
                .map_err(|err| HardwareDecodeError::Failed(ErrorCause::new(err)))?;
            Ok(DecodedJpeg::new(fd, format, dimensions, stride, len))
        }),
        calls: AtomicUsize::new(0),
    });
    let importer = Arc::new(
        GpuImporter::new(context)
            .with_jpeg_decoder(Arc::clone(&decoder) as Arc<dyn HardwareJpegDecoder>),
    );

    let prepared = importer.prepare_import(&CapturedFrame::new(
        dimensions,
        CaptureFormat::Mjpeg,
        b"not decoded on the CPU",
        0,
        11,
        12,
    ))?;
    assert_matches::assert_matches!(prepared, FrameImport::Pending(_));
    assert_eq!(decoder.calls.load(Ordering::Relaxed), 0);
    let actual = prepared.finish()?;

    assert_eq!(
        summary(&actual)?,
        (
            true,
            dimensions,
            11,
            12,
            full_range_pixels(format, &raw, 8, 6, stride)
        )
    );
    Ok(())
}

#[cfg(target_os = "linux")]
#[rstest]
#[case::unsupported(
    HardwareDecodeError::Unsupported(ErrorCause::new(std::io::Error::other("4:4:4"))),
    2
)]
#[case::failed(
    HardwareDecodeError::Failed(ErrorCause::new(std::io::Error::other("device lost"))),
    1
)]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn jpegs_that_the_hardware_does_not_decode_are_decoded_on_the_cpu(
    #[case] error: HardwareDecodeError,
    #[case] calls: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(48, 32)?;
    let mut jpeg = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpeg, 90).encode(
        &bytes(48 * 32 * 3),
        48,
        32,
        jpeg_encoder::ColorType::Rgb,
    )?;
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Mjpeg, &jpeg, 0, 11, 12);
    let mut expected = summary(&CpuImporter.import(&captured)?)?;
    expected.0 = true;
    let decoder = Arc::new(FakeDecoder {
        decode: Box::new(move || Err(error.clone())),
        calls: AtomicUsize::new(0),
    });
    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)))
        .with_jpeg_decoder(Arc::clone(&decoder) as Arc<dyn HardwareJpegDecoder>);

    let first = summary(&importer.import(&captured)?)?;
    let second = summary(&importer.import(&captured)?)?;

    assert_eq!(
        (first, second, decoder.calls.load(Ordering::Relaxed)),
        (expected.clone(), expected, calls)
    );
    Ok(())
}

/// A hardware decoder that records whether each of its decodes succeeded.
#[cfg(target_os = "linux")]
struct RecordingDecoder {
    decoder: dp2_vaapi::VaapiJpegDecoder,
    outcomes: std::sync::Mutex<Vec<bool>>,
}

#[cfg(target_os = "linux")]
impl HardwareJpegDecoder for RecordingDecoder {
    fn decode(
        &self,
        jpeg: &[u8],
        dimensions: Dimensions,
    ) -> Result<DecodedJpeg, HardwareDecodeError> {
        let decoded = self.decoder.decode(jpeg, dimensions);
        self.outcomes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(decoded.is_ok());
        decoded
    }
}

/// A camera-like 4:2:2 JPEG: gradients with a little noise, at quality 90.
#[cfg(target_os = "linux")]
fn camera_jpeg(width: u16, height: u16) -> Result<Vec<u8>, jpeg_encoder::EncodingError> {
    let noise = bytes(usize::from(width) * usize::from(height));
    let mut rgb = Vec::with_capacity(noise.len() * 3);
    for (index, grain) in noise.iter().enumerate() {
        let x = u32::try_from(index % usize::from(width)).unwrap_or(0);
        let y = u32::try_from(index / usize::from(width)).unwrap_or(0);
        let horizontal = u8::try_from(x * 200 / u32::from(width)).unwrap_or(0);
        let vertical = u8::try_from(y * 200 / u32::from(height)).unwrap_or(0);
        let grain = grain / 16;
        rgb.extend_from_slice(&[
            horizontal.saturating_add(grain),
            vertical.saturating_add(grain),
            (horizontal / 2 + vertical / 2).saturating_add(grain),
        ]);
    }
    let mut jpeg = Vec::new();
    let mut encoder = jpeg_encoder::Encoder::new(&mut jpeg, 90);
    encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_2);
    encoder.encode(&rgb, width, height, jpeg_encoder::ColorType::Rgb)?;
    Ok(jpeg)
}

/// The two decoders upsample chroma differently, so the frames differ
/// slightly at colour edges. The test requires a mean difference below 2 in
/// each colour channel.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a VA-API device that decodes JPEG, which lavapipe's check does not have"]
fn va_api_decodes_like_the_cpu_decoder() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(1280, 720)?;
    let jpeg = camera_jpeg(1280, 720)?;
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Mjpeg, &jpeg, 0, 11, 12);
    let (_, _, _, _, expected_pixels) = summary(&CpuImporter.import(&captured)?)?;
    let decoder = Arc::new(RecordingDecoder {
        decoder: dp2_vaapi::VaapiJpegDecoder::new()?,
        outcomes: std::sync::Mutex::new(Vec::new()),
    });
    let builder = PipelineController::builder(
        EffectRegistry::with_builtin_effects(),
        EffectConfig::Passthrough,
        SinkInfo {
            name: "out".into(),
            description: "Output".into(),
        },
    );
    let importer = Arc::new(
        GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Hardware)))
            .with_jpeg_decoder(Arc::clone(&decoder) as Arc<dyn HardwareJpegDecoder>)
            .with_input_preview_demand(builder.input_preview_demand()),
    );
    let controller = builder.build()?;
    let _lease = controller.lease_input()?;

    let frame = importer
        .prepare_import(&captured)?
        .wait_for_device()?
        .finish()?;
    let thumbnail = frame.device().and_then(dp2_core::DeviceFrame::thumbnail);
    let preview = downsample_preview(&frame, PreviewWidth::THUMBNAIL)?;
    let cpu_copy = VideoFrame::packed(
        dimensions,
        PixelFormat::Rgba8,
        11,
        12,
        frame.data()?.to_vec(),
    )?;
    let expected_preview = downsample_preview(&cpu_copy, PreviewWidth::THUMBNAIL)?;
    let (on_device, size, timestamp, sequence, pixels) = summary(&frame)?;
    let difference: u64 = pixels
        .iter()
        .zip(&expected_pixels)
        .map(|(actual, expected)| u64::from(actual.abs_diff(*expected)))
        .sum();
    let channels = u64::try_from(expected_pixels.len())?;
    let outcomes = decoder
        .outcomes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();

    assert_eq!(
        (
            on_device,
            size,
            timestamp,
            sequence,
            pixels.len(),
            difference < 2 * channels,
            outcomes,
            thumbnail.map(|thumbnail| thumbnail.dimensions()),
            preview == expected_preview,
        ),
        (
            true,
            dimensions,
            11,
            12,
            expected_pixels.len(),
            true,
            vec![true],
            Some(Dimensions::new(640, 360)?),
            true,
        ),
        "total difference {difference} over {channels} channels"
    );
    Ok(())
}

#[rstest]
#[case::limited601(YuvMatrix::Bt601, YuvRange::Limited, [152, 85, 23, 175, 108, 46])]
#[case::limited709(YuvMatrix::Bt709, YuvRange::Limited, [159, 88, 20, 182, 111, 43])]
#[case::full601(YuvMatrix::Bt601, YuvRange::Full, [148, 88, 34, 168, 108, 54])]
#[case::full709(YuvMatrix::Bt709, YuvRange::Full, [154, 91, 31, 174, 111, 51])]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_importer_uses_the_matrix_and_range_of_each_frame(
    #[case] matrix: YuvMatrix,
    #[case] range: YuvRange,
    #[case] pixels: [u8; 6],
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(2, 2)?;
    let captured = CapturedFrame::new(
        dimensions,
        CaptureFormat::Nv12,
        &[100, 120, 100, 120, 91, 162],
        0,
        11,
        12,
    );
    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));
    importer.import(&captured)?;

    let actual = importer.import(&captured.with_yuv_matrix(matrix).with_yuv_range(range))?;

    assert_eq!(
        summary(&actual)?,
        (true, dimensions, 11, 12, pixels.repeat(2))
    );
    Ok(())
}

#[rstest]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn gpu_imports_match_cpu_imports(
    #[values(
        CaptureFormat::Rgba,
        CaptureFormat::Rgbx,
        CaptureFormat::Bgra,
        CaptureFormat::Bgrx,
        CaptureFormat::Rgb,
        CaptureFormat::Bgr,
        CaptureFormat::Yuy2,
        CaptureFormat::I420,
        CaptureFormat::Nv12
    )]
    format: CaptureFormat,
    #[values((45, 30), (7, 5))] size: (u32, u32),
    #[values(0, 7)] row_padding: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(size.0, size.1)?;
    let width = size.0 as usize;
    let bytes_per_pixel = match format {
        CaptureFormat::Rgb | CaptureFormat::Bgr => 3,
        CaptureFormat::Yuy2 => 2,
        _ => 4,
    };
    let packed_row = width * bytes_per_pixel;
    let stride = if row_padding == 0 {
        0
    } else {
        packed_row + row_padding
    };
    let raw = bytes((packed_row + row_padding) * (size.1 as usize) * 2 + 3);
    let captured = CapturedFrame::new(dimensions, format, &raw, stride, 11, 12);
    let expected = CpuImporter.import(&captured)?;

    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));
    let actual = importer.import(&captured)?;

    let mut expected_summary = summary(&expected)?;
    expected_summary.0 = true;
    assert_eq!(
        (summary(&actual)?, actual.format()),
        (expected_summary, PixelFormat::Rgba8)
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn importers_without_a_gpu_import_on_the_cpu() -> Result<(), Box<dyn std::error::Error>> {
    let raw = bytes(6 * 4 * 3);
    let captured = CapturedFrame::new(Dimensions::new(6, 4)?, CaptureFormat::Rgb, &raw, 0, 1, 2);

    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Off)));

    assert_eq!(importer.import(&captured)?, CpuImporter.import(&captured)?);
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn imported_frames_keep_their_pixels_while_later_frames_arrive()
-> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(8, 2)?;
    let first_raw = bytes(8 * 2 * 4);
    let second_raw: Vec<u8> = first_raw.iter().map(|byte| byte ^ 0xff).collect();
    let importer = GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)));

    let first = importer.import(&CapturedFrame::new(
        dimensions,
        CaptureFormat::Rgba,
        &first_raw,
        0,
        0,
        1,
    ))?;
    let second = importer.import(&CapturedFrame::new(
        dimensions,
        CaptureFormat::Rgba,
        &second_raw,
        0,
        0,
        2,
    ))?;

    assert_eq!(
        (first.data()?, second.data()?),
        (first_raw.as_slice(), second_raw.as_slice())
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn pending_imports_keep_their_pixels_across_submissions_and_format_changes()
-> Result<(), Box<dyn std::error::Error>> {
    let importer = Arc::new(GpuImporter::new(Arc::new(LazyGpuContext::new(
        GpuPolicy::Any,
    ))));
    let dimensions = Dimensions::new(2, 1)?;
    let mut pending = Vec::new();
    let mut expected = Vec::new();
    for (sequence, (format, raw)) in [
        (CaptureFormat::Rgba, [10_u8, 20, 30, 255, 11, 21, 31, 255]),
        (CaptureFormat::Rgba, [40, 50, 60, 255, 41, 51, 61, 255]),
        (CaptureFormat::Bgra, [90, 80, 70, 255, 91, 81, 71, 255]),
    ]
    .into_iter()
    .enumerate()
    {
        let captured = CapturedFrame::new(dimensions, format, &raw, 0, 123, sequence as u64);
        pending.push(Arc::clone(&importer).prepare_import(&captured)?);
        let (_, size, timestamp, sequence, pixels) = summary(&CpuImporter.import(&captured)?)?;
        expected.push((true, size, timestamp, sequence, pixels));
    }
    drop(importer);

    let mut actual = Vec::new();
    for import in pending {
        assert_matches::assert_matches!(import, FrameImport::Pending(_));
        actual.push(summary(&import.finish()?)?);
    }
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn pending_imports_keep_their_thumbnails_when_a_slot_is_reused()
-> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(648, 4)?;
    let thumbnail_dimensions = Dimensions::new(640, 4)?;
    let builder = PipelineController::builder(
        EffectRegistry::with_builtin_effects(),
        EffectConfig::Passthrough,
        SinkInfo {
            name: "out".into(),
            description: "Output".into(),
        },
    );
    let importer = Arc::new(
        GpuImporter::new(Arc::new(LazyGpuContext::new(GpuPolicy::Any)))
            .with_input_preview_demand(builder.input_preview_demand()),
    );
    let controller = builder.build()?;
    let _lease = controller.lease_input()?;
    let colours = [[10, 20, 30, 255], [40, 50, 60, 255], [70, 80, 90, 255]];
    let submit = |sequence, colour: [u8; 4]| {
        let pixels = colour.repeat(dimensions.pixel_count());
        let captured = CapturedFrame::new(
            dimensions,
            CaptureFormat::Rgba,
            &pixels,
            dimensions.width() as usize * 4,
            0,
            sequence,
        );
        Arc::clone(&importer).prepare_import(&captured)
    };
    let first = submit(0, colours[0])?;
    let second = submit(1, colours[1])?;
    let first = first.finish()?;
    let third = submit(2, colours[2])?;

    let mut actual = Vec::new();
    for frame in [first, second.finish()?, third.finish()?] {
        let thumbnail = frame.device().and_then(dp2_core::DeviceFrame::thumbnail);
        actual.push((
            thumbnail.map(|thumbnail| thumbnail.dimensions()),
            downsample_preview(&frame, PreviewWidth::THUMBNAIL)?,
        ));
    }
    let expected = colours
        .into_iter()
        .zip(0..)
        .map(|(colour, sequence)| {
            (
                Some(thumbnail_dimensions),
                PreviewFrame {
                    dimensions: thumbnail_dimensions,
                    rgba: colour.repeat(thumbnail_dimensions.pixel_count()),
                    sequence,
                },
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
    Ok(())
}
