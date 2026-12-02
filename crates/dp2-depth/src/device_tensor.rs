// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ort builds a tensor over device memory only from a raw pointer, which it cannot check, and it lends such a tensor but cannot own one"
)]

use std::{ffi::c_void, ptr::NonNull};

use ort::{
    AsPointer,
    memory::{Allocator, MemoryInfo},
    value::{Shape, Tensor, TensorRefMut},
};

/// A tensor of `f32` values in the memory of the device that runs a
/// [`DepthSession`](crate::DepthSession): the device's own memory for a
/// session on a provider plugin's device, and host memory for a session on
/// the CPU provider.
#[derive(Debug)]
pub struct DeviceTensor {
    pointer: NonNull<c_void>,
    len: usize,
}

impl DeviceTensor {
    /// Describes `len` values at `pointer`.
    ///
    /// # Safety
    ///
    /// `pointer` must point to at least `len` `f32` values in the memory of
    /// the device that runs every session that this tensor is passed to. The
    /// memory must stay valid while a session runs on it. Nothing may write
    /// it while a session reads it as an input, and nothing else may read or
    /// write it while a session writes it as an output.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::ptr::NonNull;
    ///
    /// use dp2_depth::DeviceTensor;
    ///
    /// let mut values = vec![0.0f32; 12];
    /// let pointer = NonNull::new(values.as_mut_ptr().cast()).ok_or("null pointer")?;
    /// // SAFETY: host memory, for a session on the CPU provider, which
    /// // outlives the tensor.
    /// let tensor = unsafe { DeviceTensor::new(pointer, values.len()) };
    /// assert_eq!(tensor.len(), 12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const unsafe fn new(pointer: NonNull<c_void>, len: usize) -> Self {
        Self { pointer, len }
    }

    /// The number of values.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::ptr::NonNull;
    ///
    /// use dp2_depth::DeviceTensor;
    ///
    /// let mut values = [0.0f32; 3];
    /// let pointer = NonNull::new(values.as_mut_ptr().cast()).ok_or("null pointer")?;
    /// // SAFETY: host memory, for a session on the CPU provider.
    /// let tensor = unsafe { DeviceTensor::new(pointer, values.len()) };
    /// assert_eq!(tensor.len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the tensor has no values.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::ptr::NonNull;
    ///
    /// use dp2_depth::DeviceTensor;
    ///
    /// let mut values = [0.0f32; 1];
    /// let pointer = NonNull::new(values.as_mut_ptr().cast()).ok_or("null pointer")?;
    /// // SAFETY: host memory, for a session on the CPU provider.
    /// let tensor = unsafe { DeviceTensor::new(pointer, values.len()) };
    /// assert!(!tensor.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The tensor as an ONNX Runtime input of `shape`, in the memory that
    /// `memory` describes. `shape` must have [`DeviceTensor::len`] elements.
    pub(crate) fn as_input(
        &self,
        memory: &MemoryInfo<'_>,
        shape: [i64; 4],
    ) -> Result<TensorRefMut<'_, f32>, ort::Error> {
        // SAFETY: `new`'s caller guarantees that the pointer refers to `len`
        // values in the memory of the session's device, which `memory`
        // describes, and the caller checked that `shape` has `len` elements.
        // The tensor borrows `self`, so it cannot outlive that guarantee.
        unsafe { TensorRefMut::from_raw(memory.clone(), self.pointer.as_ptr(), Shape::new(shape)) }
    }
}

impl DeviceTensor {
    /// The tensor as an ONNX Runtime output of `shape` for a session with
    /// `allocator`, in the memory that `memory` describes. `shape` must have
    /// [`DeviceTensor::len`] elements.
    ///
    /// # Safety
    ///
    /// The returned tensor does not borrow `self`. The caller must drop it,
    /// and everything that it was passed to, before the borrow of `self`
    /// ends.
    pub(crate) unsafe fn as_output(
        &mut self,
        allocator: &Allocator,
        memory: &MemoryInfo<'_>,
        shape: &[i64],
    ) -> Result<Tensor<f32>, ort::Error> {
        let mut value = std::ptr::null_mut();
        // SAFETY: `new`'s caller guarantees that the pointer refers to `len`
        // values in the memory of the session's device, which `memory`
        // describes, and the caller checked that `shape` has `len` elements.
        // ONNX Runtime copies the shape and writes one pointer to `value`.
        let status = unsafe {
            (ort::api().CreateTensorWithDataAsOrtValue)(
                memory.ptr(),
                self.pointer.as_ptr(),
                self.len * size_of::<f32>(),
                shape.as_ptr(),
                shape.len(),
                ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &raw mut value,
            )
        };
        // SAFETY: the status comes from the call above.
        unsafe { ort::Error::result_from_status(status) }?;
        let value = NonNull::new(value)
            .ok_or_else(|| ort::Error::new("ONNX Runtime returned no tensor for the output"))?;
        // SAFETY: `value` is a new tensor of `f32` values, which this call
        // takes ownership of. ort only keeps the allocator alive for as long
        // as the tensor; the tensor does not own its values, so dropping it
        // frees none of the memory behind the pointer.
        Ok(unsafe { Tensor::from_ptr(value, Some(allocator)) })
    }
}

/// How a session describes the memory of the device that runs it.
#[derive(Debug)]
pub(crate) enum DeviceMemory {
    /// The CPU provider, whose device memory is host memory.
    Host,
    /// A provider plugin's device, with the memory information that the
    /// device reports.
    Plugin(MemoryInfo<'static>),
    /// A built-in GPU provider, whose memory dp2 cannot describe.
    Unknown,
}

impl DeviceMemory {
    /// The memory information for a tensor in the device's memory, or `None`
    /// when dp2 cannot describe it.
    pub(crate) fn info(&self) -> Option<MemoryInfo<'static>> {
        match self {
            Self::Host => Some(MemoryInfo::default().to_owned()),
            Self::Plugin(info) => Some(info.clone()),
            Self::Unknown => None,
        }
    }
}
