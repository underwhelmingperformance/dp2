// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! VA-API decoding of Motion JPEG camera frames for `dp2`.

#[cfg(target_os = "linux")]
mod decoder;
mod error;
#[cfg(any(target_os = "linux", test))]
mod jpeg;
#[cfg(any(target_os = "linux", test))]
mod layout;

#[cfg(target_os = "linux")]
pub use decoder::VaapiJpegDecoder;
pub use error::{HuffmanClass, JpegError, VaapiError};
