// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/// Why the camera could not run.
#[derive(Debug, thiserror::Error)]
pub enum CameraError {
    /// The camera runs only on Linux.
    #[error("the test camera runs only on Linux")]
    UnsupportedPlatform,
    /// A frame's size does not fit PipeWire's 32-bit sizes.
    #[error("a frame of {width}x{height} pixels is too large for PipeWire")]
    FrameTooLarge {
        /// The frame's width in pixels.
        width: u32,
        /// The frame's height in pixels.
        height: u32,
    },
    /// A frame could not be encoded as a JPEG.
    #[error("could not encode a frame as a JPEG")]
    Jpeg(#[from] jpeg_encoder::EncodingError),
    /// PipeWire returned an error.
    #[cfg(target_os = "linux")]
    #[error(transparent)]
    PipeWire(#[from] pipewire::Error),
    /// A PipeWire parameter could not be serialised.
    #[cfg(target_os = "linux")]
    #[error("could not serialise a PipeWire parameter")]
    Pod(#[from] pipewire::spa::pod::serialize::GenError),
    /// The frame timer could not be armed.
    #[cfg(target_os = "linux")]
    #[error("could not arm the frame timer")]
    Timer(#[from] pipewire::spa::utils::result::Error),
    /// A system call for a udmabuf failed.
    #[cfg(target_os = "linux")]
    #[error("could not create a udmabuf")]
    Udmabuf(#[from] rustix::io::Errno),
}
