// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU writes into memory that it exports as a DMA-BUF, as
//! `docs/gpu-output-buffers.md` describes for output buffers. lavapipe cannot
//! export DMA-BUFs, so the `gpu-passes` check skips these tests, and they run
//! on hardware such as bonington's.

#![cfg(target_os = "linux")]

use std::{sync::Arc, time::Duration};

use assert_matches::assert_matches;
use dp2_core::{
    CaptureFormat, CapturedFrame, Dimensions, DmaBufPlane, EffectConfig, EffectRegistry,
    FrameImport, FrameImporter, OutputKind, OutputMemory, OutputMemoryAllocator,
    PipelineController, PixelFormat, PreviewWidth, SinkInfo, VideoFrame, YuvMatrix, YuvRange,
    downsample_preview,
};
use dp2_gpu::{
    ExportedMemory, GpuContext, GpuError, GpuFrame, GpuImporter, GpuOutputAllocator, GpuPolicy,
    LazyGpuContext,
};
use dp2_pipewire::encode_spa_frame;
use pretty_assertions::{assert_eq, assert_ne};
use rstest::rstest;

#[test]
#[ignore = "needs a GPU that exports DMA-BUFs"]
fn dma_buf_export_allocates_fresh_memory_while_a_consumer_keeps_the_old_fd()
-> Result<(), Box<dyn std::error::Error>> {
    let allocator = GpuOutputAllocator::new(Arc::new(LazyGpuContext::new(GpuPolicy::Hardware)));
    let old = allocator
        .allocate(OutputKind::DmaBuf, "dp2-preview-release", 4096)
        .ok_or("the first DMA-BUF allocation failed")?;
    let consumer_fd = old.fd().try_clone_to_owned()?;
    drop(old);

    let replacement = allocator
        .allocate(OutputKind::DmaBuf, "dp2-preview-release", 4096)
        .ok_or("the replacement DMA-BUF allocation failed")?;

    let old_stat = rustix::fs::fstat(&consumer_fd)?;
    let new_stat = rustix::fs::fstat(replacement.fd())?;
    assert_ne!(
        (old_stat.st_dev, old_stat.st_ino),
        (new_stat.st_dev, new_stat.st_ino)
    );
    Ok(())
}

#[test]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_provides_an_input_thumbnail_on_import() -> Result<(), Box<dyn std::error::Error>>
{
    let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Hardware));
    let dimensions = Dimensions::new(1280, 720)?;
    let len = dimensions.pixel_count() * 4;
    let memory = ExportedMemory::new(lazy.get().ok_or("no GPU")?, len)?;
    let pixels = [10, 20, 30, 255];
    let work = memory.fill(u32::from_le_bytes(pixels))?;
    assert!(work.wait(Duration::from_secs(5))?);
    let captured = CapturedFrame::from_dma_buf(
        dimensions,
        CaptureFormat::Rgba,
        DmaBufPlane::new(memory.dma_buf(), 0, len),
        1280 * 4,
        11,
        12,
    );
    let builder = PipelineController::builder(
        EffectRegistry::with_builtin_effects(),
        EffectConfig::Passthrough,
        SinkInfo {
            name: "out".into(),
            description: "Output".into(),
        },
    );
    let importer =
        Arc::new(GpuImporter::new(lazy).with_input_preview_demand(builder.input_preview_demand()));
    let controller = builder.build()?;
    let _lease = controller.lease_input()?;

    let pending = importer.prepare_import(&captured)?;
    assert_matches!(&pending, FrameImport::Pending(_));
    let frame = pending.wait_for_device()?.finish()?;
    let thumbnail = frame.device().and_then(dp2_core::DeviceFrame::thumbnail);
    let preview = downsample_preview(&frame, PreviewWidth::THUMBNAIL)?;

    assert_eq!(
        (
            thumbnail.map(|thumbnail| thumbnail.dimensions()),
            preview.dimensions,
            preview.sequence,
            preview.rgba.len(),
            preview
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == pixels),
        ),
        (
            Some(Dimensions::new(640, 360)?),
            Dimensions::new(640, 360)?,
            12,
            640 * 360 * 4,
            true
        )
    );
    Ok(())
}

#[rstest]
#[case::limited(YuvRange::Limited, [159, 88, 20, 255, 182, 111, 43, 255])]
#[case::full(YuvRange::Full, [154, 91, 31, 255, 174, 111, 51, 255])]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_uses_the_negotiated_yuv_encoding_on_cpu_fallback(
    #[case] range: YuvRange,
    #[case] pixels: [u8; 8],
) -> Result<(), Box<dyn std::error::Error>> {
    let context = GpuContext::new()?;
    let memory = ExportedMemory::new(&context, 4)?;
    let work = memory.fill(u32::from_le_bytes([100, 91, 120, 162]))?;
    assert!(work.wait(Duration::from_secs(5))?);
    let dimensions = Dimensions::new(2, 1)?;
    let plane = DmaBufPlane::new(memory.dma_buf(), 0, 4);
    let captured = CapturedFrame::from_dma_buf(dimensions, CaptureFormat::Yuy2, plane, 4, 11, 12)
        .with_yuv_matrix(YuvMatrix::Bt709)
        .with_yuv_range(range);
    let importer = Arc::new(GpuImporter::new(Arc::new(LazyGpuContext::new(
        GpuPolicy::Off,
    ))));
    let expected = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 11, 12, pixels.to_vec())?;

    let pending = Arc::clone(&importer).prepare_import(&captured)?;
    assert_matches!(&pending, FrameImport::Pending(_));
    assert_eq!(
        [
            importer.import(&captured)?,
            pending.wait_for_device()?.finish()?
        ],
        [expected.clone(), expected]
    );
    Ok(())
}

#[test]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_receives_the_gpus_writes() -> Result<(), Box<dyn std::error::Error>> {
    let context = GpuContext::new()?;
    let memory = ExportedMemory::new(&context, 1000)?;

    let mut work = memory.fill(0x0403_0201)?;
    // Exporting resets the fence, so the wait polls the sync_file. A fence
    // that has already signalled exports none, which the wait also handles.
    work.export_sync_file()?;
    let finished = work.wait(Duration::from_secs(5))?;

    let expected = [1, 2, 3, 4].repeat(memory.len() / 4);
    assert_eq!((finished, memory.bytes().to_vec()), (true, expected));
    Ok(())
}

#[rstest]
#[case::rgba(PixelFormat::Rgba8)]
#[case::bgra(PixelFormat::Bgra8)]
#[case::rgb(PixelFormat::Rgb8)]
#[case::bgr(PixelFormat::Bgr8)]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_receives_a_gpu_frame_on_the_device(
    #[case] format: PixelFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let dimensions = Dimensions::new(5, 3)?;
    let raw: Vec<u8> = (0..5 * 3 * 3).collect();
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Rgb, &raw, 5 * 3, 0, 0);
    let frame = GpuImporter::new(Arc::clone(&lazy)).import(&captured)?;
    let pixels = frame
        .device()
        .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        .ok_or("the frame is not on the GPU")?
        .bytes()?
        .to_vec();
    let cpu_frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 0, pixels)?;
    let mut expected = vec![0; dimensions.pixel_count() * format.bytes_per_pixel()];
    let encoded = encode_spa_frame(&cpu_frame, format, dimensions, &mut expected)?;
    let context = lazy.get().ok_or("no GPU")?;
    let memory = ExportedMemory::new(context, expected.len())?;

    let mut write = memory
        .write_on_device(&frame, dimensions, format, encoded.stride)?
        .ok_or("the GPU frame needs the CPU")?;
    write.sync_file()?;
    let finished = write.wait(Duration::from_secs(5))?;
    let written = memory.bytes()[..expected.len()].to_vec();
    let on_cpu = memory
        .write_on_device(&cpu_frame, dimensions, format, encoded.stride)?
        .is_none();
    let allocated = GpuOutputAllocator::new(lazy)
        .allocate(OutputKind::DmaBuf, "dp2-test-output", 64)
        .is_some();

    assert_eq!(
        (finished, written, on_cpu, allocated),
        (true, expected, true, true)
    );
    Ok(())
}

#[rstest]
#[case::rgba(PixelFormat::Rgba8)]
#[case::bgra(PixelFormat::Bgra8)]
#[case::rgb(PixelFormat::Rgb8)]
#[case::bgr(PixelFormat::Bgr8)]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_receives_a_thumbnail_on_the_device(
    #[case] format: PixelFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Hardware));
    let size = Dimensions::new(1280, 4)?;
    let pixels: Vec<u8> = (0..size.pixel_count())
        .flat_map(|index| {
            [
                u8::try_from(index % 251).expect("the remainder fits in a byte"),
                u8::try_from(index % 37).expect("the remainder fits in a byte"),
                173,
                255,
            ]
        })
        .collect();
    let capture = CapturedFrame::new(size, CaptureFormat::Rgba, &pixels, 1280 * 4, 0, 0);
    let frame = GpuImporter::new(Arc::clone(&lazy)).import(&capture)?;
    let cpu_frame = VideoFrame::packed(size, PixelFormat::Rgba8, 0, 0, pixels)?;
    let preview = downsample_preview(&cpu_frame, PreviewWidth::THUMBNAIL)?;
    let mut expected = vec![0; preview.dimensions.pixel_count() * format.bytes_per_pixel()];
    let encoded = encode_spa_frame(&cpu_frame, format, preview.dimensions, &mut expected)?;
    let memory = ExportedMemory::new(lazy.get().ok_or("no GPU")?, expected.len())?;

    let write = memory
        .write_preview_on_device(&frame, preview.dimensions, format, encoded.stride)?
        .ok_or("writing the thumbnail requires the CPU")?;
    let finished = write.wait(Duration::from_secs(5))?;

    assert_eq!((finished, memory.bytes()), (true, expected.as_slice()));
    let overlap =
        memory.write_preview_on_device(&frame, preview.dimensions, format, encoded.stride);
    assert_matches!(overlap.err(), Some(err) => {
        assert_matches!(err.downcast_ref::<GpuError>(), Some(GpuError::OutputWriteInFlight));
    });
    drop(write);

    let write = memory
        .write_preview_on_device(&frame, preview.dimensions, format, encoded.stride)?
        .ok_or("rewriting the thumbnail requires the CPU")?;
    let finished = write.wait(Duration::from_secs(5))?;
    assert_eq!((finished, memory.bytes()), (true, expected.as_slice()));
    Ok(())
}

#[test]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_reuses_a_conversion_after_its_write_is_dropped()
-> Result<(), Box<dyn std::error::Error>> {
    let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Hardware));
    let context = lazy.get().ok_or("no GPU")?;
    let dimensions = Dimensions::new(4, 1)?;
    let importer = GpuImporter::new(Arc::clone(&lazy));
    let import = |pixel: [u8; 4]| {
        let pixels = pixel.repeat(dimensions.pixel_count());
        importer.import(&CapturedFrame::new(
            dimensions,
            CaptureFormat::Rgba,
            &pixels,
            16,
            0,
            0,
        ))
    };
    let first = import([10, 20, 30, 255])?;
    let second = import([40, 50, 60, 255])?;
    let a = ExportedMemory::new(context, 12)?;
    let b = ExportedMemory::new(context, 12)?;
    let write_a = a
        .write_on_device(&first, dimensions, PixelFormat::Bgr8, 12)?
        .ok_or("the first buffer needs CPU encoding")?;
    let write_b = b
        .write_on_device(&second, dimensions, PixelFormat::Bgr8, 12)?
        .ok_or("the second buffer needs CPU encoding")?;
    assert!(write_a.wait(Duration::from_secs(5))?);
    assert!(write_b.wait(Duration::from_secs(5))?);
    assert_eq!(
        (&a.bytes()[..12], &b.bytes()[..12]),
        (
            [30, 20, 10].repeat(4).as_slice(),
            [60, 50, 40].repeat(4).as_slice()
        )
    );
    let overlap = a.write_on_device(&second, dimensions, PixelFormat::Bgr8, 12);
    assert_matches!(overlap.err(), Some(err) => {
        assert_matches!(err.downcast_ref::<GpuError>(), Some(GpuError::OutputWriteInFlight));
    });
    drop(write_a);

    let rebound = a
        .write_on_device(&second, dimensions, PixelFormat::Bgr8, 12)?
        .ok_or("the rebound buffer needs CPU encoding")?;
    assert!(rebound.wait(Duration::from_secs(5))?);
    assert_eq!(&a.bytes()[..12], [60, 50, 40].repeat(4));
    drop(rebound);

    let reformatted = a
        .write_on_device(&second, dimensions, PixelFormat::Rgb8, 12)?
        .ok_or("the reformatted buffer needs CPU encoding")?;
    assert!(reformatted.wait(Duration::from_secs(5))?);
    assert_eq!(&a.bytes()[..12], [40, 50, 60].repeat(4));
    Ok(())
}
