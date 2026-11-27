// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Path, PathBuf};

use dp2_core::{Dimensions, ErrorCause, FrameRate, VideoFrame};

use crate::PipeWireError;

/// Why a video file could not be played.
#[derive(Debug, thiserror::Error)]
pub enum VideoDecodeError {
    /// The daemon stopped before the video was ready.
    #[error("shutdown cancelled the video import")]
    Cancelled,
    /// The media framework could not be set up.
    #[error("could not set up video playback")]
    Setup(#[source] ErrorCause),
    /// The file is not in a supported video container.
    #[error("unsupported video container in '{}'", path.display())]
    UnsupportedContainer {
        /// The video file.
        path: PathBuf,
    },
    /// The file could not be opened or decoded.
    #[error("could not play '{}'", path.display())]
    Play {
        /// The video file.
        path: PathBuf,
        /// Why the file could not be played.
        #[source]
        source: ErrorCause,
    },
}

/// What a playing video reports.
#[derive(Debug)]
pub enum PlaybackEvent {
    /// The next frame, which is due now.
    Frame(VideoFrame),
    /// Playback stopped by itself, for example because the file could not be
    /// decoded further.
    Ended,
}

/// Receives the events of a playing video.
pub type PlaybackCallback = Box<dyn FnMut(PlaybackEvent) + Send>;

/// A video that is playing in a loop. Dropping it stops the video.
pub struct Playback {
    frame_rate: FrameRate,
    _stop: Box<dyn Send>,
}

impl Playback {
    /// A video that plays at `frame_rate` until `stop` drops.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FrameRate;
    /// use dp2_pipewire::Playback;
    ///
    /// let rate = FrameRate::new(30, 1).expect("30 fps is a valid rate");
    /// assert_eq!(Playback::new(rate, ()).frame_rate(), rate);
    /// ```
    #[must_use]
    pub fn new(frame_rate: FrameRate, stop: impl Send + 'static) -> Self {
        Self {
            frame_rate,
            _stop: Box::new(stop),
        }
    }

    /// The rate at which the video plays.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::FrameRate;
    /// use dp2_pipewire::Playback;
    ///
    /// let rate = FrameRate::new(25, 1).expect("25 fps is a valid rate");
    /// assert_eq!(Playback::new(rate, ()).frame_rate(), rate);
    /// ```
    #[must_use]
    pub const fn frame_rate(&self) -> FrameRate {
        self.frame_rate
    }
}

/// Plays video files in a loop for publication as PipeWire cameras.
pub trait VideoPlayer: Send + Sync {
    /// Starts playing `path` in a loop, scaled to `dimensions`, and passes
    /// each frame to `on_event` when it is due. Returns once playback has
    /// started.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the file cannot be opened or decoded.
    fn play(
        &self,
        path: &Path,
        dimensions: Dimensions,
        on_event: PlaybackCallback,
    ) -> Result<Playback, PipeWireError>;
}

/// Converts a video file path into a deterministic PipeWire `node.name` slug.
///
/// # Examples
///
/// ```
/// use std::path::Path;
///
/// use dp2_pipewire::slugify_video_node_name;
///
/// assert_eq!(
///     slugify_video_node_name(Path::new("/tmp/My Flower (1).webm")),
///     "dp2-video-my-flower-1"
/// );
/// ```
#[must_use]
pub fn slugify_video_node_name(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("clip");

    let mut slug = String::from("dp2-video-");
    let mut prev_dash = true;
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug == "dp2-video" {
        slug.push_str("-clip");
    }
    slug
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::simple("/tmp/flower.webm", "dp2-video-flower")]
    #[case::punctuation("/home/me/My Clip (1)!.mp4", "dp2-video-my-clip-1")]
    #[case::symbols("/tmp/---.mkv", "dp2-video-clip")]
    fn slugifies_video_paths(#[case] path: &str, #[case] expected: &str) {
        assert_eq!(slugify_video_node_name(Path::new(path)), expected);
    }
}
