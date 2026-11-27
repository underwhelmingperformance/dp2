// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::num::NonZeroU32;

use crate::ColourBars;

/// How the camera sends its frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CameraFormat {
    /// Raw BGRA pixels.
    Bgra,
    /// One JPEG image in each buffer, as a camera that sends Motion JPEG does.
    Mjpeg,
}

/// The camera's PipeWire node and frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraConfig {
    /// The PipeWire node's name.
    pub node_name: String,
    /// The frames' size and content.
    pub bars: ColourBars,
    /// How the camera sends its frames.
    pub format: CameraFormat,
    /// The number of frames each second.
    pub frames_per_second: NonZeroU32,
}
