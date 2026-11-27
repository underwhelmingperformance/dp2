// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::os::fd::{BorrowedFd, OwnedFd};

use rustix::{
    fs::{self, MemfdFlags, SealFlags},
    io,
};
use zerocopy::IntoBytes;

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
    let bytes = values.as_bytes();
    let mut written = 0;
    while written < bytes.len() {
        written += io::pwrite(fd, &bytes[written..], written as u64)?;
    }
    Ok(())
}

/// Reads `values.len()` floats from the start of the slot `fd`.
pub(super) fn read(fd: BorrowedFd<'_>, values: &mut [f32]) -> io::Result<()> {
    let bytes = values.as_mut_bytes();
    let mut read = 0;
    while read < bytes.len() {
        let count = io::pread(fd, &mut bytes[read..], read as u64)?;
        if count == 0 {
            return Err(io::Errno::NODATA);
        }
        read += count;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsFd;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn values_written_to_a_slot_read_back_unchanged() -> io::Result<()> {
        let written: Vec<f32> = (0..1000_u16)
            .map(|index| f32::from(index) * 0.25 - 7.5)
            .collect();
        let slot = create("test", written.len())?;
        write(slot.as_fd(), &written)?;

        let mut read_back = vec![0.0; written.len()];
        read(slot.as_fd(), &mut read_back)?;

        assert_eq!(read_back, written);
        Ok(())
    }

    #[test]
    fn reading_more_values_than_the_slot_has_fails() -> io::Result<()> {
        let slot = create("test", 4)?;
        write(slot.as_fd(), &[1.0, 2.0, 3.0, 4.0])?;

        let mut too_many = vec![0.0; 5];

        assert_eq!(read(slot.as_fd(), &mut too_many), Err(io::Errno::NODATA));
        Ok(())
    }

    #[test]
    fn a_slot_cannot_grow() -> io::Result<()> {
        let slot = create("test", 2)?;

        assert_eq!(write(slot.as_fd(), &[1.0, 2.0, 3.0]), Err(io::Errno::PERM));
        Ok(())
    }
}
