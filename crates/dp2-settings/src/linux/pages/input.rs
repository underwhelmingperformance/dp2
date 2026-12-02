// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::RefCell;

use adw::prelude::*;
use dp2_core::PreviewStage;
use dp2_varlink::{CameraDiscoveryIssueInfo, SourceDeviceInfo};

use crate::{
    linux::{i18n::gettext, preview::PreviewView},
    state::{Change, SettingsState},
};

/// The Input page: the input preview, the cameras and the video files.
pub(crate) struct InputPage {
    pub(crate) root: adw::PreferencesPage,
    pub(crate) preview: PreviewView,
    cameras: adw::PreferencesGroup,
    no_cameras: adw::ActionRow,
    videos: adw::PreferencesGroup,
    choose_video: adw::ButtonRow,
    rows: RefCell<Vec<(adw::PreferencesGroup, adw::ActionRow)>>,
}

impl InputPage {
    pub(crate) fn new() -> Self {
        let root = adw::PreferencesPage::new();

        let preview = PreviewView::new();
        let preview_group = adw::PreferencesGroup::new();
        preview_group.add(&preview.root);
        root.add(&preview_group);

        let cameras = adw::PreferencesGroup::builder()
            .title(gettext("Camera"))
            .build();
        let no_cameras = adw::ActionRow::builder()
            .title(gettext(
                "No cameras found. Connect a camera, or use a video file.",
            ))
            .css_classes(["dim-label"])
            .build();
        cameras.add(&no_cameras);
        root.add(&cameras);

        let videos = adw::PreferencesGroup::builder()
            .title(gettext("Video File"))
            .description(gettext("Play a video file in a loop as the input."))
            .build();
        let choose_video = adw::ButtonRow::builder()
            .title(gettext("Choose Video…"))
            .action_name("app.choose-video")
            .build();
        videos.add(&choose_video);
        root.add(&videos);

        Self {
            root,
            preview,
            cameras,
            no_cameras,
            videos,
            choose_video,
            rows: RefCell::new(Vec::new()),
        }
    }

    pub(crate) fn render(&self, state: &SettingsState, change: &Change) {
        match change {
            Change::Connection | Change::Sources => {
                self.build_sources(state.sources());
                self.render_camera_discovery(state);
                self.render_preview(state);
            }
            Change::Status => {
                self.render_camera_discovery(state);
                self.render_preview(state);
            }
            Change::Preview(PreviewStage::Input) => self.render_preview(state),
            Change::Models | Change::Preview(PreviewStage::Output) | Change::Failed(_) => {}
        }
    }

    fn render_camera_discovery(&self, state: &SettingsState) {
        let (title, subtitle) = match state
            .status()
            .and_then(|status| status.camera_discovery_issue)
        {
            Some(CameraDiscoveryIssueInfo::NoActiveSeat) => (
                gettext("No active local session"),
                gettext("WirePlumber may hide cameras until you sign in locally."),
            ),
            None => (
                gettext("No cameras found. Connect a camera, or use a video file."),
                String::new(),
            ),
        };
        self.no_cameras.set_title(&title);
        self.no_cameras.set_subtitle(&subtitle);
    }

    fn build_sources(&self, sources: &[SourceDeviceInfo]) {
        for (group, row) in self.rows.take() {
            group.remove(&row);
        }
        self.videos.remove(&self.choose_video);
        let mut rows = Vec::new();
        for source in sources {
            let check = gtk::CheckButton::builder()
                .action_name("app.select-source")
                .action_target(&source.name.to_variant())
                .valign(gtk::Align::Center)
                .build();
            let row = adw::ActionRow::builder()
                .title(&source.description)
                .activatable_widget(&check)
                .build();
            row.add_prefix(&check);
            let group = if source.is_imported_video {
                row.set_subtitle(&gettext("Loops"));
                &self.videos
            } else {
                &self.cameras
            };
            group.add(&row);
            rows.push((group.clone(), row));
        }
        self.videos.add(&self.choose_video);
        self.no_cameras
            .set_visible(!sources.iter().any(|source| !source.is_imported_video));
        self.rows.replace(rows);
    }

    fn render_preview(&self, state: &SettingsState) {
        let has_source = state
            .status()
            .is_some_and(|status| status.source_name.is_some());
        match state.preview(PreviewStage::Input) {
            Some(frame) => self.preview.show_frame(frame),
            None if has_source => self.preview.show_placeholder(
                &gettext("Opening the Input"),
                &gettext("The first frame is on its way."),
            ),
            None => self.preview.show_placeholder(
                &gettext("No Input Selected"),
                &gettext("Choose a camera or a video file below."),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::{state::Event, testing::status};

    #[gtk::test]
    #[ignore = "needs a display; `nix flake check` runs it under Xvfb"]
    fn the_empty_camera_list_shows_the_seat_status() {
        adw::init().expect("libadwaita initialises");
        let page = InputPage::new();
        let mut state = SettingsState::default();
        let mut snapshot = status();
        snapshot.camera_discovery_issue = Some(CameraDiscoveryIssueInfo::NoActiveSeat);
        let change = state.apply(Event::Status(Box::new(snapshot)));
        page.render(&state, &change);
        let without_seat = (
            page.no_cameras.title().to_string(),
            page.no_cameras.subtitle().map(|text| text.to_string()),
        );

        let change = state.apply(Event::Status(Box::new(status())));
        page.render(&state, &change);
        let with_seat = (
            page.no_cameras.title().to_string(),
            page.no_cameras
                .subtitle()
                .filter(|text| !text.is_empty())
                .map(|text| text.to_string()),
        );

        assert_eq!(
            (without_seat, with_seat),
            (
                (
                    "No active local session".to_owned(),
                    Some("WirePlumber may hide cameras until you sign in locally.".to_owned()),
                ),
                (
                    "No cameras found. Connect a camera, or use a video file.".to_owned(),
                    None,
                ),
            ),
        );
    }
}
