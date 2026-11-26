// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "UDMABUF_CREATE is an ioctl and the frame is a shared mapping, which rustix offers only as unsafe code"
)]

use std::{
    ffi::c_void,
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::{self, NonNull},
};

use rustix::{
    fs::{self, MemfdFlags, Mode, OFlags, SealFlags},
    io,
    ioctl::{self, Ioctl, IoctlOutput, Opcode},
    mm::{self, MapFlags, ProtFlags},
    param,
};

/// The argument of `UDMABUF_CREATE`, from `linux/udmabuf.h`.
#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

/// `UDMABUF_FLAGS_CLOEXEC` from `linux/udmabuf.h`.
const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;

/// The `UDMABUF_CREATE` ioctl, which returns a new DMA-BUF.
struct Create(UdmabufCreate);

// SAFETY: the opcode matches `linux/udmabuf.h`, the argument is the
// `struct udmabuf_create` that the kernel reads, and the kernel returns a new
// file descriptor.
unsafe impl Ioctl for Create {
    type Output = OwnedFd;

    const IS_MUTATING: bool = false;

    fn opcode(&self) -> Opcode {
        ioctl::opcode::write::<UdmabufCreate>(b'u', 0x42)
    }

    fn as_ptr(&mut self) -> *mut c_void {
        (&raw mut self.0).cast()
    }

    unsafe fn output_from_ptr(out: IoctlOutput, _: *mut c_void) -> io::Result<OwnedFd> {
        // SAFETY: the kernel returned a new file descriptor, which nothing
        // else owns.
        Ok(unsafe { OwnedFd::from_raw_fd(out) })
    }
}

/// Opens `/dev/udmabuf`.
pub(super) fn open_device() -> io::Result<OwnedFd> {
    fs::open(
        "/dev/udmabuf",
        OFlags::RDWR | OFlags::CLOEXEC,
        Mode::empty(),
    )
}

/// A memfd, the DMA-BUF that `/dev/udmabuf` made from it, and a writable
/// mapping of the memfd.
pub(super) struct Udmabuf {
    dmabuf: OwnedFd,
    _memfd: OwnedFd,
    map: NonNull<c_void>,
    len: usize,
}

impl Udmabuf {
    /// Creates a DMA-BUF of at least `len` bytes, rounded up to whole pages.
    pub(super) fn new(device: BorrowedFd<'_>, len: usize) -> io::Result<Self> {
        let page = param::page_size();
        let len = len.div_ceil(page) * page;
        let memfd = fs::memfd_create(
            "dp2-test-camera",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?;
        fs::ftruncate(&memfd, len as u64)?;
        // udmabuf refuses a memfd that can still shrink.
        fs::fcntl_add_seals(&memfd, SealFlags::SHRINK)?;
        let request = UdmabufCreate {
            memfd: u32::try_from(memfd.as_raw_fd()).map_err(|_| io::Errno::BADF)?,
            flags: UDMABUF_FLAGS_CLOEXEC,
            offset: 0,
            size: len as u64,
        };
        // SAFETY: `Create` describes UDMABUF_CREATE, and `device` is
        // `/dev/udmabuf`.
        let dmabuf = unsafe { ioctl::ioctl(device, Create(request))? };
        // SAFETY: a new shared mapping of the whole memfd, which `Drop`
        // unmaps.
        let map = unsafe {
            mm::mmap(
                ptr::null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &memfd,
                0,
            )?
        };
        let map = NonNull::new(map).ok_or(io::Errno::NOMEM)?;
        Ok(Self {
            dmabuf,
            _memfd: memfd,
            map,
            len,
        })
    }

    /// The DMA-BUF.
    pub(super) fn dmabuf(&self) -> BorrowedFd<'_> {
        self.dmabuf.as_fd()
    }

    /// The DMA-BUF's size in bytes.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// The memory, through the memfd's mapping.
    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the mapping is `len` bytes long and lives as long as
        // `self`, and `&mut self` makes this the only reference to it.
        unsafe { std::slice::from_raw_parts_mut(self.map.as_ptr().cast(), self.len) }
    }
}

impl Drop for Udmabuf {
    fn drop(&mut self) {
        // SAFETY: the mapping came from `mmap` with this length, and no
        // reference to it outlives `self`.
        let _ = unsafe { mm::munmap(self.map.as_ptr(), self.len) };
    }
}
