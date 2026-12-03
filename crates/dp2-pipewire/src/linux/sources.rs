// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Mutex, MutexGuard},
};

use dp2_core::{ChangeNotifier, ChangeSubscription, SourceKind, SourceName, VideoDeviceDescriptor};

/// The video sources that a connection can open: the `Video/Source` nodes in
/// the PipeWire graph, kept up to date from registry events, and the videos
/// that the connection publishes. The cameras leave out the nodes that the
/// connection publishes itself.
#[derive(Debug, Default)]
pub(super) struct SourceList {
    state: Mutex<SourceState>,
    changes: ChangeNotifier,
}

#[derive(Debug, Default)]
struct SourceState {
    /// Cameras by registry global id.
    cameras: BTreeMap<u32, VideoDeviceDescriptor>,
    /// Node names of the outputs that this connection publishes.
    own_nodes: BTreeSet<String>,
    /// Published videos by node name.
    videos: BTreeMap<SourceName, VideoDeviceDescriptor>,
}

impl SourceList {
    fn lock(&self) -> MutexGuard<'_, SourceState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns the cameras sorted by node name.
    pub(super) fn cameras(&self) -> Vec<VideoDeviceDescriptor> {
        let mut cameras: Vec<VideoDeviceDescriptor> =
            self.lock().cameras.values().cloned().collect();
        cameras.sort_by(|a, b| a.name.cmp(&b.name));
        cameras
    }

    /// Returns the published videos sorted by node name.
    pub(super) fn videos(&self) -> Vec<VideoDeviceDescriptor> {
        self.lock().videos.values().cloned().collect()
    }

    /// Records a published video.
    pub(super) fn add_video(&self, video: VideoDeviceDescriptor) {
        self.lock().videos.insert(video.name.clone(), video);
        self.changes.notify();
    }

    /// Forgets the published video `name`.
    pub(super) fn remove_video(&self, name: &SourceName) {
        let removed = self.lock().videos.remove(name).is_some();
        if removed {
            self.changes.notify();
        }
    }

    pub(super) fn subscribe(&self) -> ChangeSubscription {
        self.changes.subscribe()
    }

    /// Records the registry global `id` if `property` describes a camera.
    pub(super) fn add_global<'a>(
        &self,
        id: u32,
        property: impl Fn(&str) -> Option<&'a str>,
    ) -> Option<SourceName> {
        let camera = camera_from_properties(property)?;
        let mut state = self.lock();
        if state.own_nodes.contains(camera.name.as_str()) {
            return None;
        }
        let name = camera.name.clone();
        state.cameras.insert(id, camera);
        drop(state);
        self.changes.notify();
        Some(name)
    }

    /// Forgets the registry global `id`.
    pub(super) fn remove_global(&self, id: u32) {
        let removed = self.lock().cameras.remove(&id).is_some();
        if removed {
            self.changes.notify();
        }
    }

    /// Leaves the node named `node_name` out of the list, because this
    /// connection publishes it.
    pub(super) fn exclude(&self, node_name: &str) {
        let mut state = self.lock();
        state.own_nodes.insert(node_name.to_owned());
        let before = state.cameras.len();
        state
            .cameras
            .retain(|_, camera| camera.name.as_str() != node_name);
        let changed = state.cameras.len() != before;
        drop(state);
        if changed {
            self.changes.notify();
        }
    }

    /// Stops leaving out `node_name`, because this connection no longer
    /// publishes it.
    pub(super) fn include(&self, node_name: &str) {
        self.lock().own_nodes.remove(node_name);
    }
}

/// Returns the camera that a `Video/Source` node describes, or `None` for any
/// other registry global. `property` looks up the global's properties.
fn camera_from_properties<'a>(
    property: impl Fn(&str) -> Option<&'a str>,
) -> Option<VideoDeviceDescriptor> {
    let media_class = property("media.class")?;
    if !media_class.starts_with("Video/Source") {
        return None;
    }
    let name = property("node.name")?.parse::<SourceName>().ok()?;
    let description = property("node.description")
        .or_else(|| property("node.nick"))
        .unwrap_or(name.as_str());
    Some(VideoDeviceDescriptor {
        description: description.to_owned(),
        name,
        kind: SourceKind::Camera,
    })
}

#[cfg(test)]
mod tests {
    use futures_util::FutureExt;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    fn camera(name: &str, description: &str) -> VideoDeviceDescriptor {
        VideoDeviceDescriptor {
            name: SourceName::new(name).expect("a test source has a name"),
            description: description.to_owned(),
            kind: SourceKind::Camera,
        }
    }

    fn lookup<'a>(properties: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<&'a str> {
        move |key| {
            properties
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, value)| *value)
        }
    }

    #[rstest]
    #[case::description(
        &[("media.class", "Video/Source"), ("node.name", "cam"), ("node.description", "Webcam")],
        Some(camera("cam", "Webcam")),
    )]
    #[case::nick_when_no_description(
        &[("media.class", "Video/Source"), ("node.name", "cam"), ("node.nick", "Nick")],
        Some(camera("cam", "Nick")),
    )]
    #[case::name_when_no_description(
        &[("media.class", "Video/Source"), ("node.name", "cam")],
        Some(camera("cam", "cam")),
    )]
    #[case::audio_node(&[("media.class", "Audio/Source"), ("node.name", "mic")], None)]
    #[case::no_name(&[("media.class", "Video/Source")], None)]
    fn recognises_cameras_from_their_properties(
        #[case] properties: &[(&str, &str)],
        #[case] expected: Option<VideoDeviceDescriptor>,
    ) {
        assert_eq!(camera_from_properties(lookup(properties)), expected);
    }

    #[test]
    fn follows_registry_events_and_leaves_out_its_own_nodes() {
        let list = SourceList::default();
        let mut changes = list.subscribe();
        list.add_global(
            7,
            lookup(&[("media.class", "Video/Source"), ("node.name", "b-cam")]),
        );
        list.add_global(
            3,
            lookup(&[("media.class", "Video/Source"), ("node.name", "a-cam")]),
        );
        list.exclude("dp2-depth");
        list.add_global(
            9,
            lookup(&[("media.class", "Video/Source"), ("node.name", "dp2-depth")]),
        );
        let listed = list.cameras();
        list.remove_global(7);

        assert_eq!(
            (
                listed,
                list.cameras(),
                changes.changed().now_or_never().is_some()
            ),
            (
                vec![camera("a-cam", "a-cam"), camera("b-cam", "b-cam")],
                vec![camera("a-cam", "a-cam")],
                true
            )
        );
    }
}
