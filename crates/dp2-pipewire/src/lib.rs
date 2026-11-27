// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Linux PipeWire video source and virtual camera sink adapter for `dp2`.

mod config;
mod error;
mod format;
#[cfg(target_os = "linux")]
mod linux;
mod manager;
#[cfg(any(target_os = "linux", test))]
mod output_buffers;
#[cfg(not(target_os = "linux"))]
mod stub;
mod video_import;

pub use config::{PipeWireSinkConfig, PipeWireSourceConfig, RateOffer};
pub use error::PipeWireError;
pub use format::{EncodedBuffer, SpaVideoFormat, encode_spa_frame};
#[cfg(target_os = "linux")]
pub use linux::{GstVideoPlayer, PipeWireConnection, PipeWireVideoSink, PipeWireVideoSource};
pub use manager::PipeWireSourceManager;
#[cfg(not(target_os = "linux"))]
pub use stub::{GstVideoPlayer, PipeWireConnection, PipeWireVideoSink, PipeWireVideoSource};
pub use video_import::{
    Playback, PlaybackCallback, PlaybackEvent, VideoDecodeError, VideoPlayer,
    slugify_video_node_name,
};
