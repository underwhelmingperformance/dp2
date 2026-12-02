// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Imports the daemon's preprocessed tensor and its depth buffers into HIP,
//! so the `MIGraphX` plugin reads the input and writes the depth on the GPU,
//! as `docs/inference-tensors.md` describes.
//!
//! The child calls the HIP runtime that the plugin has already loaded. A
//! second copy of the runtime in the process would have its own contexts and
//! could not share memory with the plugin's.

#![expect(
    unsafe_code,
    reason = "HIP is a C library, which the child reaches through the plugin's copy of it"
)]

use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    os::fd::{AsRawFd, BorrowedFd, IntoRawFd},
    ptr::{self, NonNull},
};

use dp2_core::PciAddress;
use dp2_depth::DeviceTensor;
use libloading::os::unix::{Library, RTLD_NOW};

/// The sonames of HIP's runtime, newest first.
const SONAMES: [&str; 3] = ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"];

/// `hipExternalMemoryHandleTypeOpaqueFd`. HIP imports a DMA-BUF with it.
const OPAQUE_FD: c_int = 1;

/// Why HIP could not import the tensor.
#[derive(Debug, thiserror::Error)]
pub(crate) enum HipError {
    /// The process has not loaded HIP's runtime, so no provider uses HIP.
    #[error("the process has not loaded HIP's runtime")]
    NotLoaded,
    /// HIP's runtime lacks a function that the import needs.
    #[error("HIP's runtime has no {symbol}")]
    MissingSymbol {
        /// The function's name.
        symbol: &'static str,
        /// The dynamic loader's error.
        #[source]
        source: libloading::Error,
    },
    /// A HIP call failed.
    #[error("{function} failed with HIP error {code}: {message}")]
    Call {
        /// The function.
        function: &'static str,
        /// HIP's error code.
        code: c_int,
        /// HIP's description of the error.
        message: String,
    },
    /// HIP's current device is not the GPU that the session runs on.
    #[error("HIP's device is at {hip}, not at the session's GPU {expected}")]
    WrongDevice {
        /// HIP's device's PCI address, as HIP reports it.
        hip: String,
        /// The session's GPU.
        expected: PciAddress,
    },
    /// The DMA-BUF is larger than this process can address.
    #[error("the DMA-BUF of {size} bytes is too large to address")]
    TooLarge {
        /// The DMA-BUF's size.
        size: u64,
    },
    /// The DMA-BUF's file descriptor could not be duplicated.
    #[error("could not duplicate the DMA-BUF")]
    Duplicate(#[from] std::io::Error),
    /// The DMA-BUF's size could not be read.
    #[error("could not read the DMA-BUF's size")]
    Size(#[from] rustix::io::Errno),
}

/// `hipExternalMemoryHandleDesc`'s handle union.
#[repr(C)]
#[derive(Clone, Copy)]
union HandleUnion {
    fd: c_int,
    win32: [*const c_void; 2],
    nv_sci_buf_object: *const c_void,
}

/// `hipExternalMemoryHandleDesc`.
#[repr(C)]
struct ExternalMemoryHandleDesc {
    kind: c_int,
    handle: HandleUnion,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

/// `hipExternalMemoryBufferDesc`.
#[repr(C)]
struct ExternalMemoryBufferDesc {
    offset: u64,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

/// The HIP functions that the import uses.
struct Hip {
    import: unsafe extern "C" fn(*mut *mut c_void, *const ExternalMemoryHandleDesc) -> c_int,
    mapped_buffer: unsafe extern "C" fn(
        *mut *mut c_void,
        *mut c_void,
        *const ExternalMemoryBufferDesc,
    ) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    free: unsafe extern "C" fn(*mut c_void) -> c_int,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    synchronize: unsafe extern "C" fn() -> c_int,
    pci_bus_id: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    // Dropped last, after the functions are no longer called.
    _library: Library,
}

impl Hip {
    /// The HIP runtime that the process has already loaded.
    fn loaded() -> Result<Self, HipError> {
        let library = SONAMES
            .iter()
            .find_map(|name| {
                // SAFETY: with RTLD_NOLOAD, dlopen only returns a library that
                // the process has already loaded and initialised, so no
                // initialisation routine runs.
                unsafe { Library::open(Some(*name), RTLD_NOW | libc::RTLD_NOLOAD) }.ok()
            })
            .ok_or(HipError::NotLoaded)?;
        // SAFETY: each symbol has the signature that `hip_runtime_api.h`
        // declares for it.
        unsafe {
            Ok(Self {
                import: symbol(&library, c"hipImportExternalMemory")?,
                mapped_buffer: symbol(&library, c"hipExternalMemoryGetMappedBuffer")?,
                destroy: symbol(&library, c"hipDestroyExternalMemory")?,
                free: symbol(&library, c"hipFree")?,
                get_device: symbol(&library, c"hipGetDevice")?,
                synchronize: symbol(&library, c"hipDeviceSynchronize")?,
                pci_bus_id: symbol(&library, c"hipDeviceGetPCIBusId")?,
                error_string: symbol(&library, c"hipGetErrorString")?,
                _library: library,
            })
        }
    }

    fn check(&self, code: c_int, function: &'static str) -> Result<(), HipError> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: HIP returns a static, NUL-terminated string for any code.
        let message = unsafe { CStr::from_ptr((self.error_string)(code)) };
        Err(HipError::Call {
            function,
            code,
            message: message.to_string_lossy().into_owned(),
        })
    }

    /// Checks that HIP's current device is at `expected`, when the session
    /// knows its GPU.
    fn check_device(&self, expected: Option<PciAddress>) -> Result<(), HipError> {
        let Some(expected) = expected else {
            return Ok(());
        };
        let mut device = 0;
        self.check(
            // SAFETY: `device` receives one integer.
            unsafe { (self.get_device)(&raw mut device) },
            "hipGetDevice",
        )?;
        let mut bus_id = [0 as c_char; 32];
        self.check(
            // SAFETY: the buffer has the length that the call is given.
            unsafe { (self.pci_bus_id)(bus_id.as_mut_ptr(), 32, device) },
            "hipDeviceGetPCIBusId",
        )?;
        // SAFETY: HIP writes a NUL-terminated string into the buffer.
        let hip = unsafe { CStr::from_ptr(bus_id.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if hip.parse::<PciAddress>().ok() == Some(expected) {
            return Ok(());
        }
        Err(HipError::WrongDevice { hip, expected })
    }
}

/// Reads the function `name` from `library`.
///
/// # Safety
///
/// `T` must be the function's signature.
unsafe fn symbol<T: Copy>(library: &Library, name: &'static CStr) -> Result<T, HipError> {
    // SAFETY: the caller guarantees the signature.
    unsafe { library.get::<T>(name) }
        .map(|function| *function)
        .map_err(|source| HipError::MissingSymbol {
            symbol: name.to_str().unwrap_or("a HIP function"),
            source,
        })
}

/// A DMA-BUF that HIP imported, and the device pointer to its memory.
pub(crate) struct ImportedTensor {
    pointer: NonNull<c_void>,
    memory: NonNull<c_void>,
    len: usize,
    hip: Hip,
}

// SAFETY: HIP's handles and device pointers belong to the process, not to a
// thread, and the child uses the import from one thread at a time.
unsafe impl Send for ImportedTensor {}

impl ImportedTensor {
    /// Imports the whole of `dma_buf` into HIP's current device, which must
    /// be at `gpu` when the session knows its GPU.
    pub(crate) fn import(
        dma_buf: BorrowedFd<'_>,
        gpu: Option<PciAddress>,
    ) -> Result<Self, HipError> {
        let hip = Hip::loaded()?;
        hip.check_device(gpu)?;
        // A DMA-BUF reports its size as its end.
        let size = rustix::fs::seek(dma_buf, rustix::fs::SeekFrom::End(0))?;
        let len = usize::try_from(size).map_err(|_| HipError::TooLarge { size })?;
        let fd = dma_buf.try_clone_to_owned()?;
        let handle = ExternalMemoryHandleDesc {
            kind: OPAQUE_FD,
            handle: HandleUnion { fd: fd.as_raw_fd() },
            size,
            flags: 0,
            reserved: [0; 16],
        };
        let mut memory = ptr::null_mut();
        hip.check(
            // SAFETY: the descriptor describes a DMA-BUF of `size` bytes, and
            // `memory` receives the handle.
            unsafe { (hip.import)(&raw mut memory, &raw const handle) },
            "hipImportExternalMemory",
        )?;
        // HIP owns the file descriptor after a successful import.
        let _ = fd.into_raw_fd();
        let memory = NonNull::new(memory).ok_or(HipError::Call {
            function: "hipImportExternalMemory",
            code: 0,
            message: "no handle".to_owned(),
        })?;
        let buffer = ExternalMemoryBufferDesc {
            offset: 0,
            size,
            flags: 0,
            reserved: [0; 16],
        };
        let mut pointer = ptr::null_mut();
        let mapped = hip.check(
            // SAFETY: `memory` is the handle of an import of `size` bytes.
            unsafe { (hip.mapped_buffer)(&raw mut pointer, memory.as_ptr(), &raw const buffer) },
            "hipExternalMemoryGetMappedBuffer",
        );
        let pointer = mapped.and_then(|()| {
            NonNull::new(pointer).ok_or(HipError::Call {
                function: "hipExternalMemoryGetMappedBuffer",
                code: 0,
                message: "no pointer".to_owned(),
            })
        });
        let pointer = match pointer {
            Ok(pointer) => pointer,
            Err(err) => {
                // SAFETY: nothing else refers to the import.
                let _ = unsafe { (hip.destroy)(memory.as_ptr()) };
                return Err(err);
            }
        };
        Ok(Self {
            pointer,
            memory,
            len,
            hip,
        })
    }

    /// The first `values` floats of the import, or `None` when the import is
    /// shorter.
    pub(crate) fn device_tensor(&self, values: usize) -> Option<DeviceTensor> {
        if values.checked_mul(4)? > self.len {
            return None;
        }
        // SAFETY: the pointer refers to at least `values` floats in the
        // memory of HIP's device, which `import` checked is the session's GPU,
        // and the memory lives as long as `self`. The daemon writes the
        // tensor only while it preprocesses a frame, which ends before it
        // calls `Infer`, and it preprocesses the next frame only after `Infer`
        // replies.
        Some(unsafe { DeviceTensor::new(self.pointer, values) })
    }
}

impl ImportedTensor {
    /// The first `values` floats of the import as a tensor that a session
    /// writes, or `None` when the import is shorter.
    pub(crate) fn output_tensor(&self, values: usize) -> Option<DeviceTensor> {
        if values.checked_mul(4)? > self.len {
            return None;
        }
        // SAFETY: the pointer refers to at least `values` floats in the
        // memory of HIP's device, which `import` checked is the session's GPU,
        // and the memory lives as long as `self`. The daemon lends the buffer
        // to this process before it calls `Infer`, and neither reads nor
        // writes it until `Infer` replies.
        Some(unsafe { DeviceTensor::new(self.pointer, values) })
    }

    /// Waits until HIP's device has finished the work that this process
    /// gave it. The daemon reads the import's memory through Vulkan once
    /// `Infer` replies, and Vulkan does not wait for HIP.
    pub(crate) fn synchronize(&self) -> Result<(), HipError> {
        self.hip.check(
            // SAFETY: the call takes no arguments and waits for the device
            // that the calling thread uses.
            unsafe { (self.hip.synchronize)() },
            "hipDeviceSynchronize",
        )
    }
}

impl Drop for ImportedTensor {
    fn drop(&mut self) {
        // SAFETY: the pointer and the handle come from this import, and
        // nothing uses them after it drops.
        unsafe {
            let _ = (self.hip.free)(self.pointer.as_ptr());
            let _ = (self.hip.destroy)(self.memory.as_ptr());
        }
    }
}
