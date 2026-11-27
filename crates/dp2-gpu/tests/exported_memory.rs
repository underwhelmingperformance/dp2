// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU writes into memory that it exports as a DMA-BUF, as
//! `docs/gpu-output-buffers.md` describes for output buffers. lavapipe cannot
//! export DMA-BUFs, so the `gpu-passes` check skips these tests, and they run
//! on hardware such as bonington's.

#![cfg(target_os = "linux")]

use std::{sync::Arc, time::Duration};

use dp2_core::{
    CaptureFormat, CapturedFrame, Dimensions, FrameImporter, OutputKind, OutputMemory,
    OutputMemoryAllocator, PixelFormat, VideoFrame,
};
use dp2_gpu::{
    ExportedMemory, GpuContext, GpuFrame, GpuImporter, GpuOutputAllocator, GpuPolicy,
    LazyGpuContext,
};
use pretty_assertions::assert_eq;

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

#[test]
#[ignore = "needs a GPU that exports DMA-BUFs, which lavapipe cannot; run it on hardware"]
fn dma_buf_export_receives_a_gpu_frame_on_the_device() -> Result<(), Box<dyn std::error::Error>> {
    let lazy = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let dimensions = Dimensions::new(4, 2)?;
    let raw: Vec<u8> = (0..4 * 2 * 3).collect();
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Rgb, &raw, 4 * 3, 0, 0);
    let frame = GpuImporter::new(Arc::clone(&lazy)).import(&captured)?;
    let expected = frame
        .device()
        .and_then(|pixels| pixels.as_any().downcast_ref::<GpuFrame>())
        .ok_or("the frame is not on the GPU")?
        .bytes()?
        .to_vec();
    let context = lazy.get().ok_or("no GPU")?;
    let memory = ExportedMemory::new(context, expected.len())?;
    let cpu_frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 0, expected.clone())?;

    let mut write = memory
        .write_on_device(&frame, PixelFormat::Rgba8, 4 * 4)?
        .ok_or("the GPU frame needs the CPU")?;
    write.sync_file()?;
    let finished = write.wait(Duration::from_secs(5))?;
    let written = memory.bytes()[..expected.len()].to_vec();
    let on_cpu = memory
        .write_on_device(&cpu_frame, PixelFormat::Rgba8, 4 * 4)?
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
