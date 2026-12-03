// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{path::Path, sync::Arc};

use dp2_core::{
    CameraDemand, ChangeNotifier, ChangeSubscription, FrameImporter, FrameRate,
    OutputMemoryAllocator, SinkError, SinkInfo, SourceError, SourceInfo, SourceName, SourceStop,
    VideoDeviceDescriptor, VideoFrame, VideoSink, VideoSource,
};

use crate::{
    PipeWireError, PipeWireSinkConfig, PipeWireSourceConfig, Playback, PlaybackCallback,
    VideoPlayer,
};

/// Placeholder PipeWire connection on non-Linux targets.
#[derive(Debug, Clone)]
pub struct PipeWireConnection {
    changes: ChangeNotifier,
}

impl PipeWireConnection {
    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`] when compiled for
    /// a non-Linux operating system.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_pipewire::{PipeWireConnection, PipeWireError};
    ///
    /// let result = PipeWireConnection::connect(None);
    /// assert!(matches!(result, Err(PipeWireError::UnsupportedPlatform)));
    /// ```
    pub fn connect(_remote_name: Option<&str>) -> Result<Self, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`] when compiled for
    /// a non-Linux operating system.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::CpuImporter;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireError};
    ///
    /// let result = PipeWireConnection::connect_with(None, Arc::new(CpuImporter));
    /// assert!(matches!(result, Err(PipeWireError::UnsupportedPlatform)));
    /// ```
    pub fn connect_with(
        _remote_name: Option<&str>,
        _importer: Arc<dyn FrameImporter>,
    ) -> Result<Self, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`] when compiled for
    /// a non-Linux operating system.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::CpuImporter;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireError};
    ///
    /// let result = PipeWireConnection::connect_with_outputs(None, Arc::new(CpuImporter), None);
    /// assert!(matches!(result, Err(PipeWireError::UnsupportedPlatform)));
    /// ```
    pub fn connect_with_outputs(
        _remote_name: Option<&str>,
        _importer: Arc<dyn FrameImporter>,
        _allocator: Option<Arc<dyn OutputMemoryAllocator>>,
    ) -> Result<Self, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::SourceTarget;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _source = connection.open_capture(PipeWireSourceConfig::new(SourceTarget::Default))?;
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn open_capture(
        &self,
        _config: PipeWireSourceConfig,
    ) -> Result<PipeWireVideoSource, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSinkConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let config = PipeWireSinkConfig::new("dp2-depth", "Depth Camera", Dimensions::new(640, 480)?);
    /// let _sink = connection.open_output(config)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open_output(
        &self,
        _config: PipeWireSinkConfig,
    ) -> Result<PipeWireVideoSink, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Publishes a virtual camera and records in `demand` whether a consumer
    /// reads it.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{CameraDemand, Dimensions};
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSinkConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let config = PipeWireSinkConfig::new("dp2-depth", "Depth Camera", Dimensions::new(640, 480)?);
    /// let _sink = connection.open_output_with_demand(config, CameraDemand::default())?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open_output_with_demand(
        &self,
        _config: PipeWireSinkConfig,
        _demand: CameraDemand,
    ) -> Result<PipeWireVideoSink, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Sets the source whose modes the virtual camera advertises.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::SourceName;
    /// use dp2_pipewire::PipeWireConnection;
    /// let connection = PipeWireConnection::connect(None)?;
    /// connection.set_camera_source(Some(SourceName::new("my-camera")?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_camera_source(&self, _source: Option<SourceName>) {}

    /// Returns no cameras on non-Linux targets.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// assert!(connection.cameras().is_empty());
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn cameras(&self) -> Vec<VideoDeviceDescriptor> {
        Vec::new()
    }

    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{GstVideoPlayer, PipeWireConnection, PipeWireSinkConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let config = PipeWireSinkConfig::new("dp2-video-clip", "clip.webm", Dimensions::new(2, 2)?);
    /// let _published = connection.publish_video(config, Path::new("clip.webm"), &GstVideoPlayer)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn publish_video(
        &self,
        _config: PipeWireSinkConfig,
        _path: &Path,
        _player: &dyn VideoPlayer,
    ) -> Result<VideoDeviceDescriptor, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Returns [`PipeWireError::UnsupportedPlatform`] on non-Linux targets.
    ///
    /// # Errors
    ///
    /// Always returns [`PipeWireError::UnsupportedPlatform`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::SourceName;
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// connection.remove_video(&SourceName::new("dp2-video-clip")?)?;
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn remove_video(&self, _name: &SourceName) -> Result<(), PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }

    /// Returns no videos on non-Linux targets.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// assert!(connection.videos().is_empty());
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn videos(&self) -> Vec<VideoDeviceDescriptor> {
        Vec::new()
    }

    /// Returns a subscription that never wakes on non-Linux targets.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _changes = connection.subscribe();
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn subscribe(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }
}

/// Placeholder PipeWire capture source on non-Linux targets.
#[derive(Debug)]
pub struct PipeWireVideoSource {
    info: SourceInfo,
}

impl PipeWireVideoSource {
    /// Attaches a stop signal (no-op on non-Linux targets).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{SourceStop, SourceTarget};
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _source = connection
    ///     .open_capture(PipeWireSourceConfig::new(SourceTarget::Default))?
    ///     .with_stop(SourceStop::new());
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn with_stop(self, _stop: SourceStop) -> Self {
        self
    }
}

impl VideoSource for PipeWireVideoSource {
    fn info(&self) -> Option<SourceInfo> {
        Some(self.info.clone())
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        Err(PipeWireError::UnsupportedPlatform.into())
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        None
    }
}

/// Placeholder PipeWire virtual camera sink on non-Linux targets.
#[derive(Debug)]
pub struct PipeWireVideoSink {
    info: SinkInfo,
}

impl VideoSink for PipeWireVideoSink {
    fn info(&self) -> SinkInfo {
        self.info.clone()
    }

    fn publish_frame(&mut self, _frame: &VideoFrame) -> Result<(), SinkError> {
        Err(PipeWireError::UnsupportedPlatform.into())
    }
}

/// Placeholder video player on non-Linux targets.
#[derive(Debug, Clone, Copy, Default)]
pub struct GstVideoPlayer;

impl GstVideoPlayer {
    pub(crate) fn cancellable(_shutdown: dp2_core::SourceStop) -> Self {
        Self
    }
}

impl VideoPlayer for GstVideoPlayer {
    fn play(
        &self,
        _path: &Path,
        _dimensions: dp2_core::Dimensions,
        _on_event: PlaybackCallback,
    ) -> Result<Playback, PipeWireError> {
        Err(PipeWireError::UnsupportedPlatform)
    }
}

impl dp2_core::PreviewOutputFactory for PipeWireConnection {
    fn open(
        &self,
        _stage: dp2_core::PreviewStage,
        _dimensions: dp2_core::Dimensions,
    ) -> Result<dp2_core::PreviewOutput, dp2_core::SinkError> {
        Err(PipeWireError::UnsupportedPlatform.into())
    }
}
