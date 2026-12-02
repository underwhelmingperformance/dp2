// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::PreviewStage;
use dp2_varlink::{
    EffectInfo, ModelsStateReply, PreviewFrameInfo, PreviewStreamInfo, SourceDeviceInfo,
    StatusSnapshot,
};

use crate::{
    models::ModelsView,
    performance::{PerformanceWarning, loading_model, performance_warning},
};

/// Whether the app is connected to the daemon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Connection {
    /// The app is connecting.
    #[default]
    Connecting,
    /// The app follows the daemon's state.
    Connected,
    /// The connection ended. The app connects again when the user asks.
    Lost,
}

/// Something that the daemon or the connection reported.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event {
    /// The app connected and listed the daemon's effects.
    Connected {
        /// The effects that the daemon offers.
        effects: Vec<EffectInfo>,
    },
    /// The app is connecting again.
    Reconnecting,
    /// The connection ended.
    Lost,
    /// The daemon's status changed.
    Status(Box<StatusSnapshot>),
    /// The list of sources changed.
    Sources(Vec<SourceDeviceInfo>),
    /// The models, the jobs or the download policy changed.
    Models(ModelsStateReply),
    /// A request failed. The window shows the message briefly.
    Failed {
        /// The message to show.
        message: String,
    },
    /// The PipeWire node of a preview changed.
    PreviewStream {
        /// The stage of the preview.
        stage: PreviewStage,
        /// The node, or `None` while the stage has no preview.
        stream: Option<PreviewStreamInfo>,
    },
    /// The newest frame of a preview changed.
    Preview {
        /// The stage of the preview.
        stage: PreviewStage,
        /// The frame, or `None` while the stage has none.
        frame: Option<PreviewFrameInfo>,
    },
}

/// The part of the state that an event changed, so a view redraws only what
/// depends on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Change {
    /// The connection, and with it everything else.
    Connection,
    /// The status.
    Status,
    /// The list of sources.
    Sources,
    /// The models, the jobs or the download policy.
    Models,
    /// A preview.
    Preview(PreviewStage),
    /// A request failed, with the message to show.
    Failed(String),
}

/// Everything that the settings window shows, as the daemon last reported
/// it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct SettingsState {
    connection: Connection,
    effects: Vec<EffectInfo>,
    status: Option<StatusSnapshot>,
    sources: Vec<SourceDeviceInfo>,
    models: Option<ModelsStateReply>,
    input_preview: Option<PreviewFrameInfo>,
    output_preview: Option<PreviewFrameInfo>,
}

impl SettingsState {
    /// Applies `event` and returns what it changed.
    ///
    /// When the connection is lost the previews are cleared, because no new
    /// frames arrive. The rest is kept, so the window can show the last known
    /// state behind the reconnection prompt.
    pub(crate) fn apply(&mut self, event: Event) -> Change {
        match event {
            Event::Connected { effects } => {
                self.connection = Connection::Connected;
                self.effects = effects;
                Change::Connection
            }
            Event::Reconnecting => {
                self.connection = Connection::Connecting;
                Change::Connection
            }
            Event::Lost => {
                self.connection = Connection::Lost;
                self.input_preview = None;
                self.output_preview = None;
                Change::Connection
            }
            Event::Status(status) => {
                self.status = Some(*status);
                Change::Status
            }
            Event::Sources(sources) => {
                self.sources = sources;
                Change::Sources
            }
            Event::Models(models) => {
                self.models = Some(models);
                Change::Models
            }
            Event::Failed { message } => Change::Failed(message),
            Event::PreviewStream { stage, .. } => {
                match stage {
                    PreviewStage::Input => self.input_preview = None,
                    PreviewStage::Output => self.output_preview = None,
                }
                Change::Preview(stage)
            }
            Event::Preview { stage, frame } => {
                match stage {
                    PreviewStage::Input => self.input_preview = frame,
                    PreviewStage::Output => self.output_preview = frame,
                }
                Change::Preview(stage)
            }
        }
    }

    /// Returns whether the app is connected.
    #[must_use]
    pub(crate) const fn connection(&self) -> Connection {
        self.connection
    }

    /// Returns the effects that the daemon offers.
    #[must_use]
    pub(crate) fn effects(&self) -> &[EffectInfo] {
        &self.effects
    }

    /// Returns the daemon's status, once it has reported one.
    #[must_use]
    pub(crate) const fn status(&self) -> Option<&StatusSnapshot> {
        self.status.as_ref()
    }

    /// Returns the cameras and imported videos.
    #[must_use]
    pub(crate) fn sources(&self) -> &[SourceDeviceInfo] {
        &self.sources
    }

    /// Returns the newest frame of `stage`, if there is one.
    #[must_use]
    pub(crate) const fn preview(&self, stage: PreviewStage) -> Option<&PreviewFrameInfo> {
        match stage {
            PreviewStage::Input => self.input_preview.as_ref(),
            PreviewStage::Output => self.output_preview.as_ref(),
        }
    }

    /// Returns the model rows, the Steady Depth switch and the download
    /// policy, once the daemon has reported its models.
    #[must_use]
    pub(crate) fn models(&self) -> Option<ModelsView> {
        let active = self
            .status
            .as_ref()
            .and_then(|status| status.active_model.as_deref());
        self.models
            .as_ref()
            .map(|models| ModelsView::new(models, active))
    }

    /// Whether the daemon moves each depth map along with the picture, once
    /// the daemon's status is known.
    #[must_use]
    pub(crate) fn motion_compensation(&self) -> Option<bool> {
        self.status
            .as_ref()
            .map(|status| status.motion_compensation)
    }

    /// Whether the active effect has no depth because its model is loading:
    /// for the first time, or again after the daemon unloaded it.
    #[must_use]
    pub(crate) fn loading_model(&self) -> bool {
        let jobs = self.models.as_ref().map_or(&[][..], |models| &models.jobs);
        self.status
            .as_ref()
            .is_some_and(|status| loading_model(status, &self.effects, jobs))
    }

    /// Returns the warning to show under the previews when depth estimation
    /// runs on the CPU or cannot keep up with the input. While the model
    /// loads, depth has no speed to judge.
    #[must_use]
    pub(crate) fn performance_warning(&self) -> Option<PerformanceWarning> {
        if self.loading_model() {
            return None;
        }
        let status = self.status.as_ref()?;
        let models = self.models()?;
        let source_is_video = status.source_name.as_ref().is_some_and(|name| {
            self.sources
                .iter()
                .any(|source| &source.name == name && source.is_imported_video)
        });
        performance_warning(status, &self.effects, &models, source_is_video)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::testing::{catalogue, effects, frame, status};

    fn camera() -> SourceDeviceInfo {
        SourceDeviceInfo {
            name: "cam0".into(),
            description: "Camera".into(),
            is_imported_video: false,
            video_path: None,
        }
    }

    #[test]
    fn a_new_state_is_connecting_and_empty() {
        let state = SettingsState::default();

        assert_eq!(
            (
                state.connection(),
                state.effects(),
                state.status(),
                state.sources(),
                state.preview(PreviewStage::Input),
                state.preview(PreviewStage::Output),
                state.models(),
                state.loading_model(),
                state.performance_warning(),
            ),
            (
                Connection::Connecting,
                &[][..],
                None,
                &[][..],
                None,
                None,
                None,
                false,
                None,
            )
        );
    }

    #[test]
    fn the_state_keeps_what_the_daemon_reports() {
        let mut state = SettingsState::default();

        let changes = [
            Event::Connected { effects: effects() },
            Event::Status(Box::new(status())),
            Event::Sources(vec![camera()]),
            Event::Models(catalogue(&[])),
        ]
        .map(|event| state.apply(event));

        assert_eq!(
            (
                changes,
                state.connection(),
                state.effects(),
                state.status(),
                state.sources(),
                state.models(),
            ),
            (
                [
                    Change::Connection,
                    Change::Status,
                    Change::Sources,
                    Change::Models,
                ],
                Connection::Connected,
                &effects()[..],
                Some(&status()),
                &[camera()][..],
                Some(ModelsView::new(&catalogue(&[]), None)),
            )
        );
    }

    #[test]
    fn connecting_again_after_a_lost_connection_shows_the_app_as_connecting() {
        let mut state = SettingsState::default();
        state.apply(Event::Lost);

        let change = state.apply(Event::Reconnecting);

        assert_eq!(
            (change, state.connection()),
            (Change::Connection, Connection::Connecting)
        );
    }

    #[test]
    fn a_failed_request_reports_its_message_and_changes_nothing() {
        let mut state = SettingsState::default();

        let change = state.apply(Event::Failed {
            message: "offline".into(),
        });

        assert_eq!(
            (change, state),
            (Change::Failed("offline".into()), SettingsState::default())
        );
    }

    #[test]
    fn a_new_preview_stream_clears_the_frame_of_its_stage() {
        let mut state = SettingsState::default();
        state.apply(Event::Preview {
            stage: PreviewStage::Input,
            frame: Some(frame(1)),
        });
        state.apply(Event::Preview {
            stage: PreviewStage::Output,
            frame: Some(frame(2)),
        });

        let change = state.apply(Event::PreviewStream {
            stage: PreviewStage::Input,
            stream: None,
        });

        assert_eq!(
            (
                change,
                state.preview(PreviewStage::Input),
                state.preview(PreviewStage::Output),
            ),
            (Change::Preview(PreviewStage::Input), None, Some(&frame(2)))
        );
    }

    #[test]
    fn losing_the_connection_clears_the_previews_and_keeps_the_rest() {
        let mut state = SettingsState::default();
        state.apply(Event::Connected {
            effects: Vec::new(),
        });
        state.apply(Event::Status(Box::new(status())));
        state.apply(Event::Preview {
            stage: PreviewStage::Input,
            frame: Some(frame(1)),
        });
        state.apply(Event::Preview {
            stage: PreviewStage::Output,
            frame: Some(frame(2)),
        });

        let change = state.apply(Event::Lost);

        assert_eq!(
            (change, state),
            (
                Change::Connection,
                SettingsState {
                    connection: Connection::Lost,
                    status: Some(status()),
                    ..SettingsState::default()
                }
            )
        );
    }

    #[test]
    fn the_motion_compensation_setting_follows_the_daemons_status() {
        let mut state = SettingsState::default();
        let before = state.motion_compensation();

        let change = state.apply(Event::Status(Box::new(StatusSnapshot {
            motion_compensation: true,
            ..status()
        })));

        assert_eq!(
            (before, change, state.motion_compensation()),
            (None, Change::Status, Some(true))
        );
    }
}
