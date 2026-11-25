// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Checks the Varlink interface description against its snapshot, which the
//! GNOME Shell extension's tests read. Run with `DP2_UPDATE_IDL=1` to write a
//! new snapshot after changing the interface.

use std::path::PathBuf;

use dp2_core::{EffectConfig, EffectRegistry, PipelineController, SinkInfo};
use dp2_varlink::{INTERFACE_NAME, serve_on_socket};
use pretty_assertions::assert_eq;
use tokio::sync::oneshot;
use zlink::varlink_service::Proxy as _;

fn snapshot_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("uk.org.orangesquash.dp2.varlink")
}

#[tokio::test]
async fn the_interface_description_matches_its_snapshot() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let socket = dir.path().join("dp2.sock");
    let controller = PipelineController::builder(
        EffectRegistry::with_builtin_effects(),
        EffectConfig::Passthrough,
        SinkInfo {
            name: "dp2-depth".into(),
            description: "Depth".into(),
        },
    )
    .build()?;
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server = serve_on_socket(&socket, controller, async move {
        let _ = shutdown_rx.await;
    });
    let client = async {
        let mut connection = zlink::tokio::unix::connect(&socket).await?;
        let name = zlink::names::InterfaceName::try_from(INTERFACE_NAME)?;
        let description = connection
            .get_interface_description(name)
            .await?
            .map_err(|err| format!("the daemon refused the description: {err:?}"))?
            .as_raw()
            .map(str::to_owned)
            .ok_or("the description has no text")?;
        let _ = shutdown_tx.send(());
        Ok::<_, Box<dyn std::error::Error>>(description)
    };
    let (serving, description) = tokio::join!(server, client);
    serving?;
    let description = description?;
    let description = description.trim_end();

    if std::env::var_os("DP2_UPDATE_IDL").is_some() {
        std::fs::write(snapshot_path(), format!("{description}\n"))?;
    }
    assert_eq!(
        description,
        std::fs::read_to_string(snapshot_path())?.trim_end()
    );
    Ok(())
}
