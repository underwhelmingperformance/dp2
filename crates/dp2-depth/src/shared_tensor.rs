// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::os::fd::BorrowedFd;

/// A DMA-BUF that contains the model's input tensor, which the GPU
/// preprocessing wrote. A session in another process can import it and read
/// the tensor on the GPU, as `docs/inference-tensors.md` describes.
#[derive(Debug, Clone, Copy)]
pub struct SharedTensor<'a> {
    dma_buf: BorrowedFd<'a>,
    len: usize,
}

impl<'a> SharedTensor<'a> {
    /// Describes `dma_buf`, whose memory is `len` bytes long and starts with
    /// the tensor's values.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_depth::SharedTensor;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let shared = SharedTensor::new(file.as_fd(), 4096);
    /// assert_eq!(shared.len(), 4096);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn new(dma_buf: BorrowedFd<'a>, len: usize) -> Self {
        Self { dma_buf, len }
    }

    /// The DMA-BUF.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::{AsFd, AsRawFd};
    ///
    /// use dp2_depth::SharedTensor;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// let shared = SharedTensor::new(file.as_fd(), 4096);
    /// assert_eq!(shared.dma_buf().as_raw_fd(), file.as_raw_fd());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn dma_buf(&self) -> BorrowedFd<'a> {
        self.dma_buf
    }

    /// The length of the DMA-BUF's memory in bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_depth::SharedTensor;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// assert_eq!(SharedTensor::new(file.as_fd(), 16).len(), 16);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the DMA-BUF's memory is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::os::fd::AsFd;
    ///
    /// use dp2_depth::SharedTensor;
    ///
    /// let file = std::fs::File::open("/dev/null")?;
    /// assert!(!SharedTensor::new(file.as_fd(), 16).is_empty());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}
