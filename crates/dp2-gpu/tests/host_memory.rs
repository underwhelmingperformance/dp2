// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU writes into a memfd through an imported mapping, and a consumer
//! that reads the memfd sees the result, as `docs/gpu-output-buffers.md`
//! describes for output buffers.

#![cfg(target_os = "linux")]

use std::{fs::File, os::unix::fs::FileExt, time::Duration};

use dp2_gpu::{GpuContext, HostMemory};
use pretty_assertions::assert_eq;

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn the_gpu_writes_into_an_imported_memfd() -> Result<(), Box<dyn std::error::Error>> {
    let context = GpuContext::new()?;
    let memory = HostMemory::new(&context, "dp2-test-output", 1000)?;

    let mut work = memory.fill(0x0403_0201)?;
    // Exporting resets the fence, so the wait polls the sync_file. A fence
    // that has already signalled exports none, which the wait also handles.
    work.export_sync_file()?;
    let finished = work.wait(Duration::from_secs(5))?;
    let mapped = memory.bytes().to_vec();
    let mut read = vec![0; memory.len()];
    File::from(memory.fd().try_clone_to_owned()?).read_exact_at(&mut read, 0)?;

    let expected = [1, 2, 3, 4].repeat(memory.len() / 4);
    assert_eq!((finished, mapped, read), (true, expected.clone(), expected));
    Ok(())
}
