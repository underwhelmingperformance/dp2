// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

use dp2_core::{ErrorCause, FrameError, SinkError, SourceError, SourceName};
use thiserror::Error;

use crate::VideoDecodeError;

/// The layout of a video buffer that dp2 reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferLayout {
    /// Packed YUV 4:2:2.
    Yuy2,
    /// Planar YUV 4:2:0.
    I420,
    /// Semi-planar YUV 4:2:0.
    Nv12,
    /// Packed RGB or RGBA.
    Packed,
    /// A buffer of the virtual camera's output stream.
    Output,
}

impl fmt::Display for BufferLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Yuy2 => "YUY2",
            Self::I420 => "I420",
            Self::Nv12 => "NV12",
            Self::Packed => "packed video",
            Self::Output => "output",
        })
    }
}

/// Errors returned by the PipeWire video source and virtual camera sink
/// adapters.
#[derive(Debug, Error)]
pub enum PipeWireError {
    /// PipeWire runtime support is only available on Linux.
    #[error("PipeWire video streams are only supported on Linux")]
    UnsupportedPlatform,

    /// Connecting to the PipeWire daemon failed.
    #[cfg(target_os = "linux")]
    #[error("could not connect to PipeWire")]
    Connect(#[source] pipewire::Error),

    /// The thread that runs the PipeWire main loop could not start.
    #[error("could not start the PipeWire thread")]
    ThreadSpawn(#[source] std::io::Error),

    /// Creating or connecting a PipeWire stream failed.
    #[cfg(target_os = "linux")]
    #[error("could not create or connect a PipeWire stream")]
    Stream(#[source] pipewire::Error),

    /// PipeWire reported that a stream failed, with its message.
    #[error("the PipeWire stream failed: {0}")]
    StreamFailed(String),

    /// A SPA pod could not be serialised.
    #[cfg(target_os = "linux")]
    #[error("could not serialise a SPA pod")]
    PodSerialize(#[source] pipewire::spa::pod::serialize::GenError),

    /// A serialised SPA pod could not be read back.
    #[error("could not read back a serialised SPA pod")]
    InvalidPod,

    /// A frame is too large to describe in a PipeWire buffer.
    #[error("a {width}x{height} frame is too large for a PipeWire buffer")]
    FrameTooLarge {
        /// The frame's width in pixels.
        width: u32,
        /// The frame's height in pixels.
        height: u32,
    },

    /// A video buffer is smaller than its format needs.
    #[error("the {layout} buffer has {actual} bytes, and {required} are needed")]
    BufferTooSmall {
        /// The buffer's layout.
        layout: BufferLayout,
        /// The buffer's size.
        actual: usize,
        /// The size that the format needs.
        required: usize,
    },

    /// A looping video has no frames to publish.
    #[error("cannot publish a looping video without frames")]
    NoFrames,

    /// A video file could not be decoded.
    #[error(transparent)]
    Decode(#[from] VideoDecodeError),

    /// A video format cannot be converted to the format that is needed, for
    /// example a YUV format to an interleaved RGB [`dp2_core::PixelFormat`].
    #[error("unsupported video format: {0}")]
    UnsupportedFormat(String),

    /// A capture stream's camera was removed from the PipeWire graph, for
    /// example because it was unplugged.
    #[error("the camera was removed")]
    CameraRemoved,

    /// No published video has this node name.
    #[error("no published video is named '{0}'")]
    UnknownVideo(SourceName),

    /// Background PipeWire worker thread stopped unexpectedly.
    #[error("PipeWire worker thread disconnected")]
    WorkerDisconnected,

    /// Frame validation failed.
    #[error(transparent)]
    Frame(#[from] FrameError),
}

impl From<PipeWireError> for SourceError {
    fn from(value: PipeWireError) -> Self {
        match value {
            PipeWireError::WorkerDisconnected | PipeWireError::CameraRemoved => Self::Disconnected,
            PipeWireError::UnsupportedFormat(format) => Self::UnsupportedFormat(format),
            other => Self::Backend(ErrorCause::new(other)),
        }
    }
}

impl From<PipeWireError> for SinkError {
    fn from(value: PipeWireError) -> Self {
        match value {
            PipeWireError::WorkerDisconnected => Self::Disconnected,
            PipeWireError::UnsupportedFormat(format) => Self::UnsupportedFormat(format),
            other => Self::Backend(ErrorCause::new(other)),
        }
    }
}
