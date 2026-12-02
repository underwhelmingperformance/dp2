// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::PreviewStage;
use dp2_varlink::{
    EffectInfo, ModelsStateReply, PreviewFrameInfo, PreviewStreamInfo, SourceDeviceInfo,
    StatusSnapshot,
};

use crate::{
    ModelsView, PerformanceWarning,
    performance::{loading_model, performance_warning},
};

/// Whether the app is connected to the daemon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Connection {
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
pub enum Event {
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
pub enum Change {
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
pub struct SettingsState {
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
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::{Change, Connection, Event, SettingsState};
    ///
    /// let mut state = SettingsState::default();
    /// let change = state.apply(Event::Connected {
    ///     effects: Vec::new(),
    /// });
    /// assert_eq!(
    ///     (change, state.connection()),
    ///     (Change::Connection, Connection::Connected)
    /// );
    /// ```
    pub fn apply(&mut self, event: Event) -> Change {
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
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::{Connection, SettingsState};
    ///
    /// assert_eq!(
    ///     SettingsState::default().connection(),
    ///     Connection::Connecting
    /// );
    /// ```
    #[must_use]
    pub const fn connection(&self) -> Connection {
        self.connection
    }

    /// Returns the effects that the daemon offers.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert!(SettingsState::default().effects().is_empty());
    /// ```
    #[must_use]
    pub fn effects(&self) -> &[EffectInfo] {
        &self.effects
    }

    /// Returns the daemon's status, once it has reported one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert_eq!(SettingsState::default().status(), None);
    /// ```
    #[must_use]
    pub const fn status(&self) -> Option<&StatusSnapshot> {
        self.status.as_ref()
    }

    /// Returns the cameras and imported videos.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert!(SettingsState::default().sources().is_empty());
    /// ```
    #[must_use]
    pub fn sources(&self) -> &[SourceDeviceInfo] {
        &self.sources
    }

    /// Returns the newest frame of `stage`, if there is one.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::PreviewStage;
    /// use dp2_settings::SettingsState;
    ///
    /// assert_eq!(SettingsState::default().preview(PreviewStage::Input), None);
    /// ```
    #[must_use]
    pub const fn preview(&self, stage: PreviewStage) -> Option<&PreviewFrameInfo> {
        match stage {
            PreviewStage::Input => self.input_preview.as_ref(),
            PreviewStage::Output => self.output_preview.as_ref(),
        }
    }

    /// Returns the model rows, the Steady Depth switch and the download
    /// policy, once the daemon has reported its models.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert_eq!(SettingsState::default().models(), None);
    /// ```
    #[must_use]
    pub fn models(&self) -> Option<ModelsView> {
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
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert_eq!(SettingsState::default().motion_compensation(), None);
    /// ```
    #[must_use]
    pub fn motion_compensation(&self) -> Option<bool> {
        self.status
            .as_ref()
            .map(|status| status.motion_compensation)
    }

    /// Whether the active effect has no depth because its model is loading:
    /// for the first time, or again after the daemon unloaded it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert!(!SettingsState::default().loading_model());
    /// ```
    #[must_use]
    pub fn loading_model(&self) -> bool {
        let jobs = self.models.as_ref().map_or(&[][..], |models| &models.jobs);
        self.status
            .as_ref()
            .is_some_and(|status| loading_model(status, &self.effects, jobs))
    }

    /// Returns the warning to show under the previews when depth estimation
    /// runs on the CPU or cannot keep up with the input. While the model
    /// loads, depth has no speed to judge.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_settings::SettingsState;
    ///
    /// assert_eq!(SettingsState::default().performance_warning(), None);
    /// ```
    #[must_use]
    pub fn performance_warning(&self) -> Option<PerformanceWarning> {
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
    use crate::testing::{frame, status};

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
