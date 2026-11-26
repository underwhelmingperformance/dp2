// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{collections::BTreeMap, path::Path, sync::Arc};

use dp2_core::{
    ChangeSubscription, Dimensions, SourceError, SourceFactory, SourceName, SourceStop,
    SourceTarget, VideoDeviceDescriptor, VideoSource,
};

use crate::{
    FfmpegVideoDecoder, PipeWireConnection, PipeWireSinkConfig, PipeWireSourceConfig, RateOffer,
    VideoFileDecoder, slugify_video_node_name,
};

/// Manages PipeWire camera discovery, runtime [`crate::PipeWireVideoSource`]
/// opening, and imported looping video files published as PipeWire
/// `Video/Source` nodes, all on one [`PipeWireConnection`].
pub struct PipeWireSourceManager {
    connection: PipeWireConnection,
    import_dimensions: Dimensions,
    max_import_frames: usize,
    decoder: Arc<dyn VideoFileDecoder>,
}

impl PipeWireSourceManager {
    /// Creates a source manager that opens cameras and publishes imported
    /// videos on `connection`. Imported videos are scaled to
    /// `import_dimensions`.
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
            max_import_frames: 150,
            decoder: Arc::new(FfmpegVideoDecoder::default()),
        }
    }

    /// Replaces the [`VideoFileDecoder`] used when importing video files.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{Dimensions, FrameRate};
    /// use dp2_pipewire::{FfmpegVideoDecoder, PipeWireConnection, PipeWireSourceManager};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _manager = PipeWireSourceManager::new(connection, Dimensions::new(640, 480)?).with_decoder(
    ///     Arc::new(FfmpegVideoDecoder::new(
    ///         "ffmpeg",
    ///         FrameRate::new(15, 1).expect("15 fps is a valid rate"),
    ///     )),
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_decoder(mut self, decoder: Arc<dyn VideoFileDecoder>) -> Self {
        self.decoder = decoder;
        self
    }

    /// Sets the maximum number of frames decoded from each imported video clip.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceManager};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _manager = PipeWireSourceManager::new(connection, Dimensions::new(640, 480)?)
    ///     .with_max_import_frames(60);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_max_import_frames(mut self, max_frames: usize) -> Self {
        self.max_import_frames = max_frames.max(1);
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
        let decoded = self
            .decoder
            .decode(path, self.import_dimensions, self.max_import_frames)?;
        let base_name = slugify_video_node_name(path);
        let description = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(&base_name)
            .to_owned();
        let mut config = PipeWireSinkConfig::new(&base_name, description, decoded.dimensions);
        config.framerate = decoded.frame_rate;
        config.rate_offer = RateOffer::Exact;
        Ok(self.connection.publish_video(config, path, decoded)?)
    }

    fn remove_video(&self, name: &SourceName) -> Result<(), SourceError> {
        Ok(self.connection.remove_video(name)?)
    }
}
