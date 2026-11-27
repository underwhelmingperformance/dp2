// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::{CameraConfig, CameraError};

/// Returns [`CameraError::UnsupportedPlatform`], because the camera needs
/// PipeWire and `/dev/udmabuf`.
///
/// # Errors
///
/// Always returns [`CameraError::UnsupportedPlatform`].
///
/// # Examples
///
/// ```
/// use std::num::NonZeroU32;
///
/// use dp2_test_camera::{CameraConfig, CameraError, CameraFormat, ColourBars, run};
///
/// let config = CameraConfig {
///     node_name: "dp2-test-camera".to_owned(),
///     bars: ColourBars::new(320, 180),
///     format: CameraFormat::Bgra,
///     frames_per_second: NonZeroU32::MIN,
/// };
/// assert!(matches!(
///     run(&config),
///     Err(CameraError::UnsupportedPlatform)
/// ));
/// ```
pub fn run(config: &CameraConfig) -> Result<(), CameraError> {
    let _ = config;
    Err(CameraError::UnsupportedPlatform)
}
