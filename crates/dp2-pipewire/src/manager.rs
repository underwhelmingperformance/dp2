// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{collections::BTreeMap, path::Path, sync::Arc};

use dp2_core::{
    ChangeSubscription, Dimensions, SourceError, SourceFactory, SourceName, SourceStop,
    SourceTarget, VideoDeviceDescriptor, VideoSource,
};

use crate::{
    GstVideoPlayer, PipeWireConnection, PipeWireSinkConfig, PipeWireSourceConfig, VideoPlayer,
    video_import::slugify_video_node_name,
};

/// Manages PipeWire camera discovery, runtime [`crate::PipeWireVideoSource`]
/// opening, and imported looping video files published as PipeWire
/// `Video/Source` nodes, all on one [`PipeWireConnection`].
pub struct PipeWireSourceManager {
    connection: PipeWireConnection,
    import_dimensions: Dimensions,
    player: Arc<dyn VideoPlayer>,
}

impl PipeWireSourceManager {
    /// Creates a source manager that opens cameras and publishes imported
    /// videos on `connection`. Imported videos play with [`GstVideoPlayer`],
    /// scaled to `import_dimensions`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceManager};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _manager = PipeWireSourceManager::new(connection, Dimensions::new(640, 480)?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new(connection: PipeWireConnection, import_dimensions: Dimensions) -> Self {
        Self {
            connection,
            import_dimensions,
            player: Arc::new(GstVideoPlayer),
        }
    }

    /// Cancels video imports when shutdown is requested.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{Dimensions, SourceStop};
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceManager};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _manager = PipeWireSourceManager::new(connection, Dimensions::new(640, 480)?)
    ///     .with_shutdown(SourceStop::new());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_shutdown(self, shutdown: SourceStop) -> Self {
        self.with_player(Arc::new(GstVideoPlayer::cancellable(shutdown)))
    }

    /// Replaces the [`VideoPlayer`] that plays imported video files.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{GstVideoPlayer, PipeWireConnection, PipeWireSourceManager};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _manager = PipeWireSourceManager::new(connection, Dimensions::new(640, 480)?)
    ///     .with_player(Arc::new(GstVideoPlayer));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_player(mut self, player: Arc<dyn VideoPlayer>) -> Self {
        self.player = player;
        self
    }
}

impl SourceFactory for PipeWireSourceManager {
    fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError> {
        let mut by_name: BTreeMap<SourceName, VideoDeviceDescriptor> = BTreeMap::new();

        for device in self.connection.cameras() {
            by_name.insert(device.name.clone(), device);
        }
        for video in self.connection.videos() {
            by_name.insert(video.name.clone(), video);
        }

        Ok(by_name.into_values().collect())
    }

    fn subscribe(&self) -> ChangeSubscription {
        self.connection.subscribe()
    }

    fn open_source(
        &self,
        target: &SourceTarget,
        stop: SourceStop,
    ) -> Result<Box<dyn VideoSource>, SourceError> {
        let cfg = PipeWireSourceConfig::new(target.clone());
        let source = self.connection.open_capture(cfg)?.with_stop(stop);
        Ok(Box::new(source))
    }

    fn import_video(&self, path: &Path) -> Result<VideoDeviceDescriptor, SourceError> {
        let base_name = slugify_video_node_name(path);
        let description = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(&base_name)
            .to_owned();
        let config = PipeWireSinkConfig::new(&base_name, description, self.import_dimensions);
        Ok(self
            .connection
            .publish_video(config, path, self.player.as_ref())?)
    }

    fn remove_video(&self, name: &SourceName) -> Result<(), SourceError> {
        Ok(self.connection.remove_video(name)?)
    }
}
