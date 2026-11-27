// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! A PipeWire camera for dp2's VM tests. Its buffers are DMA-BUFs that
//! `/dev/udmabuf` makes from memfds, so a Vulkan driver that maps the
//! DMA-BUFs it imports, such as lavapipe, can import them. Every frame shows
//! the same colour bars.

mod bars;
mod config;
mod error;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(any(target_os = "linux", test))]
mod privacy;
#[cfg(not(target_os = "linux"))]
mod stub;

pub use bars::ColourBars;
pub use config::{CameraConfig, CameraFormat};
pub use error::CameraError;
#[cfg(target_os = "linux")]
pub use linux::run;
#[cfg(not(target_os = "linux"))]
pub use stub::run;
