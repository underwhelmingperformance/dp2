// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::os::fd::{BorrowedFd, OwnedFd};

use rustix::{
    fs::{self, MemfdFlags, SealFlags},
    io,
};

/// Creates a memfd of `len` 32-bit floats, sealed so that neither process
/// can change its size.
pub(super) fn create(name: &str, len: usize) -> io::Result<OwnedFd> {
    let memfd = fs::memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
    fs::ftruncate(&memfd, (len * 4) as u64)?;
    fs::fcntl_add_seals(
        &memfd,
        SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
    )?;
    Ok(memfd)
}

/// Writes `values` at the start of the slot `fd`.
pub(super) fn write(fd: BorrowedFd<'_>, values: &[f32]) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let mut written = 0;
    while written < bytes.len() {
        written += io::pwrite(fd, &bytes[written..], written as u64)?;
    }
    Ok(())
}

/// Reads `values.len()` floats from the start of the slot `fd`.
pub(super) fn read(fd: BorrowedFd<'_>, values: &mut [f32], bytes: &mut Vec<u8>) -> io::Result<()> {
    bytes.resize(values.len() * 4, 0);
    let mut read = 0;
    while read < bytes.len() {
        let count = io::pread(fd, &mut bytes[read..], read as u64)?;
        if count == 0 {
            return Err(io::Errno::NODATA);
        }
        read += count;
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    for (value, chunk) in values.iter_mut().zip(chunks) {
        *value = f32::from_ne_bytes(*chunk);
    }
    Ok(())
}
