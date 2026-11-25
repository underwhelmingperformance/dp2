// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use dp2_core::{Dimensions, PixelFormat, VideoFrame};

use crate::PipeWireError;

/// Why a video file could not be decoded.
#[derive(Debug, thiserror::Error)]
pub enum VideoDecodeError {
    /// ffmpeg takes the path as text, and this path is not valid UTF-8.
    #[error("the video path '{}' is not valid UTF-8", .0.display())]
    NonUtf8Path(PathBuf),
    /// ffmpeg could not be started.
    #[error("could not run ffmpeg")]
    Spawn(#[source] std::io::Error),
    /// ffmpeg exited with a failure, and wrote `stderr`.
    #[error("ffmpeg could not decode '{}': {stderr}", path.display())]
    Ffmpeg {
        /// The video file.
        path: PathBuf,
        /// What ffmpeg wrote to its standard error.
        stderr: String,
    },
    /// The video decoded to less than one full frame.
    #[error("'{}' contains no full frames", .0.display())]
    NoFrames(PathBuf),
}

/// Decoded RGBA8 frames ready to loop into a virtual PipeWire camera device.
#[derive(Debug, Clone)]
pub struct DecodedVideo {
    /// Decoded frame dimensions.
    pub dimensions: Dimensions,
    /// Target playback interval between consecutive frames.
    pub frame_interval: Duration,
    /// Decoded frames in display order.
    pub frames: Vec<VideoFrame>,
}

/// Decodes a video file into RGBA8 frames for looping PipeWire publication.
pub trait VideoFileDecoder: Send + Sync {
    /// Decodes up to `max_frames` frames from `path`, scaled to `target_dims`.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the file cannot be read or decoded.
    fn decode(
        &self,
        path: &Path,
        target_dims: Dimensions,
        max_frames: usize,
    ) -> Result<DecodedVideo, PipeWireError>;
}

/// [`VideoFileDecoder`] backed by the `ffmpeg` command-line tool.
#[derive(Debug, Clone)]
pub struct FfmpegVideoDecoder {
    ffmpeg_bin: String,
    framerate_fps: u32,
}

impl Default for FfmpegVideoDecoder {
    fn default() -> Self {
        Self::new("ffmpeg", 15)
    }
}

impl FfmpegVideoDecoder {
    /// Creates an `FFmpeg` decoder invoking `ffmpeg_bin` at `framerate_fps`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_pipewire::FfmpegVideoDecoder;
    ///
    /// let _decoder = FfmpegVideoDecoder::new("ffmpeg", 15);
    /// ```
    #[must_use]
    pub fn new(ffmpeg_bin: impl Into<String>, framerate_fps: u32) -> Self {
        Self {
            ffmpeg_bin: ffmpeg_bin.into(),
            framerate_fps: framerate_fps.max(1),
        }
    }
}

impl VideoFileDecoder for FfmpegVideoDecoder {
    fn decode(
        &self,
        path: &Path,
        target_dims: Dimensions,
        max_frames: usize,
    ) -> Result<DecodedVideo, PipeWireError> {
        let Some(path_str) = path.to_str() else {
            return Err(VideoDecodeError::NonUtf8Path(path.to_path_buf()).into());
        };

        let vf = format!(
            "fps={},scale={}:{}",
            self.framerate_fps,
            target_dims.width(),
            target_dims.height()
        );
        let output = Command::new(&self.ffmpeg_bin)
            .args([
                "-v",
                "error",
                "-i",
                path_str,
                "-frames:v",
                &max_frames.max(1).to_string(),
                "-vf",
                &vf,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-",
            ])
            .output()
            .map_err(VideoDecodeError::Spawn)?;

        if !output.status.success() {
            return Err(VideoDecodeError::Ffmpeg {
                path: path.to_path_buf(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            }
            .into());
        }

        let frame_bytes = target_dims.pixel_count() * PixelFormat::Rgba8.bytes_per_pixel();
        if output.stdout.len() < frame_bytes {
            return Err(VideoDecodeError::NoFrames(path.to_path_buf()).into());
        }

        let interval_ns = 1_000_000_000u64 / u64::from(self.framerate_fps);
        let mut frames = Vec::new();
        for (idx, chunk) in output.stdout.chunks_exact(frame_bytes).enumerate() {
            let seq = u64::try_from(idx + 1).unwrap_or(u64::MAX);
            frames.push(VideoFrame::packed(
                target_dims,
                PixelFormat::Rgba8,
                seq.saturating_mul(interval_ns),
                seq,
                chunk.to_vec(),
            )?);
        }

        Ok(DecodedVideo {
            dimensions: target_dims,
            frame_interval: Duration::from_nanos(interval_ns),
            frames,
        })
    }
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
