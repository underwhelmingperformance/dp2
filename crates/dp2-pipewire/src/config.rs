// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::num::NonZeroU32;

use dp2_core::{Dimensions, FrameRate, PixelFormat, SourceTarget};

/// The frame rate that a virtual camera advertises unless its configuration
/// sets another.
const DEFAULT_SINK_FRAMERATE: FrameRate =
    FrameRate::whole(NonZeroU32::new(30).expect("30 is not zero"));

/// Configuration for capturing video frames from an existing PipeWire node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeWireSourceConfig {
    /// The node to capture from.
    pub target: SourceTarget,
    /// Client stream name registered with PipeWire.
    pub stream_name: String,
    /// Maximum buffered frames kept between the PipeWire thread and the
    /// pipeline thread.
    pub queue_capacity: usize,
}

impl PipeWireSourceConfig {
    /// Creates a capture configuration targeting `target` with sensible
    /// defaults.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceTarget;
    /// use dp2_pipewire::PipeWireSourceConfig;
    ///
    /// let cfg = PipeWireSourceConfig::new(SourceTarget::named("my-camera"));
    /// assert_eq!(cfg.target, SourceTarget::named("my-camera"));
    /// assert_eq!(cfg.queue_capacity, 2);
    /// ```
    #[must_use]
    pub fn new(target: SourceTarget) -> Self {
        Self {
            target,
            stream_name: "dp2-capture".into(),
            queue_capacity: 2,
        }
    }
}

/// Configuration for publishing processed frames as a PipeWire virtual camera
/// device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeWireSinkConfig {
    /// PipeWire `node.name` property for the virtual camera.
    pub node_name: String,
    /// Human-readable `node.description` shown in video applications.
    pub node_description: String,
    /// Video dimensions advertised by the virtual camera stream.
    pub dimensions: Dimensions,
    /// Pixel format advertised by the virtual camera stream.
    pub format: PixelFormat,
    /// Nominal frame rate advertised by the virtual camera stream.
    pub framerate: FrameRate,
}

impl PipeWireSinkConfig {
    /// Creates a virtual camera configuration with the given node name,
    /// description, and output dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Dimensions, PixelFormat};
    /// use dp2_pipewire::PipeWireSinkConfig;
    ///
    /// let cfg = PipeWireSinkConfig::new(
    ///     "dp2-depth",
    ///     "Depth Pro 2 Camera",
    ///     Dimensions::new(640, 480)?,
    /// );
    /// assert_eq!(cfg.node_name, "dp2-depth");
    /// assert_eq!(cfg.format, PixelFormat::Rgba8);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub fn new(
        node_name: impl Into<String>,
        node_description: impl Into<String>,
        dimensions: Dimensions,
    ) -> Self {
        Self {
            node_name: node_name.into(),
            node_description: node_description.into(),
            dimensions,
            format: PixelFormat::Rgba8,
            framerate: DEFAULT_SINK_FRAMERATE,
        }
    }
}
