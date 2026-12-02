// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::PathBuf;

use dp2_core::PreviewStage;
use dp2_varlink::EffectSettings;

/// A request from the settings window to the daemon or to the connection.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Command {
    /// Apply the effect settings.
    SetEffect(EffectSettings),
    /// Read the named source.
    SetSource(String),
    /// Import a video file as a looping source and read it.
    ImportVideo(PathBuf),
    /// Make the model active, downloading it first if necessary.
    SetModel(String),
    /// Download the model without making it active.
    DownloadModel(String),
    /// Cancel the unfinished job.
    CancelJob(u64),
    /// Remove the model's downloaded file.
    RemoveModel(String),
    /// Allow or forbid model downloads.
    SetDownloadsAllowed(bool),
    /// Turn on or off moving each depth map along with the picture.
    SetMotionCompensation(bool),
    /// Check the downloaded models for newer versions.
    RefreshModels,
    /// Reset the temporal state of a steady model.
    ResetDepth,
    /// Follow a preview, or stop following it. Following the input keeps the
    /// input open while the camera is off.
    WatchPreview {
        /// The preview's stage.
        stage: PreviewStage,
        /// Whether to follow it.
        watching: bool,
    },
    /// Follow byte previews after a video stream could not be opened.
    PreviewStreamFailed {
        /// The stage of the preview.
        stage: PreviewStage,
    },
    /// Connect again after the connection was lost.
    Reconnect,
}
