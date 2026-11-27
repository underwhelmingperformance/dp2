// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::{CameraDiscoveryIssue, PipelineController, SourceKind, VideoDeviceDescriptor};
use futures_util::StreamExt;
use tracing::debug;
use zbus::{Connection, MatchRule, MessageStream, OwnedObjectPath, Proxy, message::Type};

const LOGIN: &str = "org.freedesktop.login1";

pub(super) async fn monitor(controller: PipelineController) {
    if let Err(err) = watch(&controller).await {
        debug!(error = %err, "could not monitor the local camera seat");
    }
    controller.set_camera_discovery_issue(None);
}

async fn watch(controller: &PipelineController) -> zbus::Result<()> {
    let connection = Connection::system().await?;
    let rule = MatchRule::builder()
        .msg_type(Type::Signal)
        .sender(LOGIN)
        .path_namespace("/org/freedesktop/login1")
        .build()?;
    let mut signals = MessageStream::for_match_rule(rule, &connection, None).await?;
    let mut sources_changed = controller.subscribe_sources();
    let mut active = active_local_session(&connection).await.ok();

    loop {
        let issue = controller
            .list_sources()
            .ok()
            .and_then(|sources| discovery_issue(active, &sources));
        controller.set_camera_discovery_issue(issue);

        tokio::select! {
            signal = signals.next() => {
                if signal.transpose()?.is_none() {
                    return Ok(());
                }
                active = active_local_session(&connection).await.ok();
            }
            () = sources_changed.changed() => {}
        }
    }
}

async fn active_local_session(connection: &Connection) -> zbus::Result<bool> {
    let user = Proxy::new(
        connection,
        LOGIN,
        "/org/freedesktop/login1/user/self",
        "org.freedesktop.login1.User",
    )
    .await?;
    let sessions: Vec<(String, OwnedObjectPath)> = user.get_property("Sessions").await?;
    for (_, path) in sessions {
        let session = Proxy::new(connection, LOGIN, path, "org.freedesktop.login1.Session").await?;
        let active: bool = session.get_property("Active").await?;
        let (seat, _): (String, OwnedObjectPath) = session.get_property("Seat").await?;
        if active && !seat.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn discovery_issue(
    active_seat: Option<bool>,
    sources: &[VideoDeviceDescriptor],
) -> Option<CameraDiscoveryIssue> {
    (active_seat == Some(false)
        && !sources
            .iter()
            .any(|source| source.kind == SourceKind::Camera))
    .then_some(CameraDiscoveryIssue::NoActiveSeat)
}

#[cfg(test)]
mod tests {
    use dp2_core::SourceName;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::inactive(Some(false), vec![], Some(CameraDiscoveryIssue::NoActiveSeat))]
    #[case::active(Some(true), vec![], None)]
    #[case::unknown(None, vec![], None)]
    #[case::a_camera_is_visible(Some(false), vec![SourceKind::Camera], None)]
    #[case::an_imported_video_is_visible(
        Some(false), vec![SourceKind::ImportedVideo { path: "clip.webm".into() }],
        Some(CameraDiscoveryIssue::NoActiveSeat),
    )]
    fn only_an_empty_camera_list_and_known_inactive_seat_explain_missing_cameras(
        #[case] active_seat: Option<bool>,
        #[case] kinds: Vec<SourceKind>,
        #[case] expected: Option<CameraDiscoveryIssue>,
    ) -> Result<(), dp2_core::InvalidSourceName> {
        let sources = kinds
            .into_iter()
            .map(|kind| {
                Ok(VideoDeviceDescriptor {
                    name: SourceName::new("source")?,
                    description: "Source".into(),
                    kind,
                })
            })
            .collect::<Result<Vec<_>, dp2_core::InvalidSourceName>>()?;

        assert_eq!(discovery_issue(active_seat, &sources), expected);
        Ok(())
    }
}
