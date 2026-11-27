// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! End-to-end integration tests running `dp2` inside a Linux VM against an
//! isolated PipeWire daemon, a video-backed PipeWire source device, a real
//! Depth Pro 2 ONNX model, and the live Varlink control API.

#![cfg(target_os = "linux")]

#[path = "../../dp2-pipewire/tests/support/mod.rs"]
mod support;

use std::{
    os::unix::net::UnixListener,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use dp2_core::{
    ChangeSubscription, Colormap, DepthMapConfig, Dimensions, EffectConfig, FrameError,
    SourceTarget, VideoFrame, VideoSource,
};
use dp2_pipewire::{
    GstVideoPlayer, PipeWireConnection, PipeWireSinkConfig, PipeWireSourceConfig,
    PipeWireVideoSource,
};
use dp2_varlink::{CameraStateInfo, Dp2VarlinkClient};
use pretty_assertions::assert_eq;
use support::{ChildGuard, activated, start_pipewire};

const REMOTE_NAME: &str = "pipewire-dp2-test";
const SOURCE_NODE: &str = "dp2-test-camera";
const SINK_NODE: &str = "dp2-depth-test";
const FRAME_WIDTH: u32 = 640;
const FRAME_HEIGHT: u32 = 480;

/// Waits for changes to the camera list until it includes `node_name`.
async fn wait_for_camera(
    connection: &PipeWireConnection,
    changes: &mut ChangeSubscription,
    node_name: &str,
) {
    while !connection
        .cameras()
        .iter()
        .any(|camera| camera.name.as_str() == node_name)
    {
        changes.changed().await;
    }
}

fn is_grayscale_frame(frame: &VideoFrame) -> Result<bool, FrameError> {
    let rgb = frame.to_rgb8()?;
    let (pixels, _) = rgb.as_chunks::<3>();
    Ok(pixels
        .iter()
        .all(|&[r, g, b]| r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1))
}

fn luma_std_dev(frame: &VideoFrame) -> Result<f64, FrameError> {
    let rgb = frame.to_rgb8()?;
    let (pixels, _) = rgb.as_chunks::<3>();
    #[expect(
        clippy::cast_precision_loss,
        reason = "frame pixel count fits comfortably in f64 mantissa"
    )]
    let count = pixels.len() as f64;
    let mean: f64 = pixels
        .iter()
        .map(|&[r, g, b]| (f64::from(r) + f64::from(g) + f64::from(b)) / 3.0)
        .sum::<f64>()
        / count;
    let variance: f64 = pixels
        .iter()
        .map(|&[r, g, b]| {
            let luma = (f64::from(r) + f64::from(g) + f64::from(b)) / 3.0;
            (luma - mean).powi(2)
        })
        .sum::<f64>()
        / count;
    Ok(variance.sqrt())
}

fn mean_abs_diff(a: &VideoFrame, b: &VideoFrame) -> Result<f64, FrameError> {
    let a_rgb = a.to_rgb8()?;
    let b_rgb = b.to_rgb8()?;
    let len = a_rgb.len().min(b_rgb.len());
    #[expect(
        clippy::cast_precision_loss,
        reason = "byte count fits comfortably in f64 mantissa"
    )]
    let denom = len as f64;
    Ok(a_rgb[..len]
        .iter()
        .zip(&b_rgb[..len])
        .map(|(&x, &y)| f64::from(x.abs_diff(y)))
        .sum::<f64>()
        / denom)
}

fn spawn_dp2_daemon(
    runtime_dir: &Path,
    model_path: &Path,
    ort_dylib: &str,
    varlink_socket: &Path,
) -> Result<ChildGuard, Box<dyn std::error::Error>> {
    let listener = UnixListener::bind(varlink_socket)?;
    let child = activated(env!("CARGO_BIN_EXE_dp2"), listener, runtime_dir)?
        .env("DP2_LOG", "info")
        .stderr(Stdio::inherit())
        .args([
            "run",
            "--source",
            SOURCE_NODE,
            "--sink-name",
            SINK_NODE,
            "--sink-description",
            "Depth Pro 2 Integration Camera",
            "--width",
            &FRAME_WIDTH.to_string(),
            "--height",
            &FRAME_HEIGHT.to_string(),
            "--format",
            "rgba",
            "--pipewire-remote",
            REMOTE_NAME,
            "--model",
            model_path.to_str().expect("UTF-8 model path"),
            "--ort-dylib",
            ort_dylib,
            "--effect",
            "depth-map",
            "--execution-provider",
            "cpu",
            "--gpu",
            "off",
            "--no-auto-download",
            "--colormap",
            "turbo",
        ])
        .spawn()?;
    Ok(ChildGuard(child))
}

fn assert_varlink_introspection(varlink_socket: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let introspect = Command::new("varlinkctl")
        .args([
            "introspect",
            varlink_socket.to_str().expect("UTF-8 socket path"),
            dp2_varlink::INTERFACE_NAME,
        ])
        .output()?;
    assert!(
        introspect.status.success(),
        "varlinkctl introspect failed: {}",
        String::from_utf8_lossy(&introspect.stderr)
    );
    let idl = String::from_utf8_lossy(&introspect.stdout);
    assert!(idl.contains("method GetStatus"));
    assert!(idl.contains("method SetEffect"));
    assert!(idl.contains("method WatchStatus"));
    Ok(())
}

/// Reads frames from `consumer` until one satisfies `condition`.
fn wait_for_frame(
    consumer: &mut PipeWireVideoSource,
    condition: impl Fn(&VideoFrame) -> Result<bool, FrameError>,
) -> Result<(), Box<dyn std::error::Error>> {
    loop {
        let frame = consumer.next_frame()?.expect("dp2's PipeWire device ended");
        if condition(&frame)? {
            return Ok(());
        }
    }
}

async fn verify_depth_and_hot_swap(
    varlink_socket: &Path,
    consumer: &mut PipeWireVideoSource,
    first_source_frame: &VideoFrame,
    dims: Dimensions,
) -> Result<(), Box<dyn std::error::Error>> {
    let depth_turbo_frame = consumer
        .next_frame()?
        .expect("dp2's PipeWire device ended before its first frame");
    assert_eq!(depth_turbo_frame.dimensions(), dims);
    let std_dev = luma_std_dev(&depth_turbo_frame)?;
    assert!(
        std_dev > 10.0,
        "expected non-flat depth map output, got std_dev={std_dev}"
    );
    assert!(
        !is_grayscale_frame(&depth_turbo_frame)?,
        "expected coloured Turbo depth map"
    );
    assert!(
        mean_abs_diff(&depth_turbo_frame, first_source_frame)? > 20.0,
        "depth map should differ substantially from raw input RGB frame"
    );

    let mut client = Dp2VarlinkClient::connect(varlink_socket).await?;
    let status = client.get_status().await?;
    assert_eq!(status.state, CameraStateInfo::Streaming);
    assert_eq!(status.source_name.as_deref(), Some(SOURCE_NODE));
    assert_eq!(status.sink_name, SINK_NODE);
    assert_eq!(status.active_effect.id, "depth-map");
    assert!(status.frames_processed >= 1);
    assert!(status.last_inference_ms.is_some());
    assert!(status.last_focal_length_px.is_some());

    client
        .set_effect(&EffectConfig::DepthMap(DepthMapConfig {
            colormap: Colormap::Grayscale,
            range: None,
            invert: false,
        }))
        .await?;
    client.reset_depth_state().await?;

    wait_for_frame(consumer, |frame| {
        Ok(is_grayscale_frame(frame)? && luma_std_dev(frame)? > 5.0)
    })?;

    client.set_effect(&EffectConfig::Passthrough).await?;
    wait_for_frame(consumer, |frame| Ok(!is_grayscale_frame(frame)?))?;

    client.shutdown().await?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires Linux VM with PipeWire, WirePlumber, GStreamer, ONNX Runtime, model, and test video"]
async fn pipewire_depth_pro_2_end_to_end_and_varlink_hot_swap()
-> Result<(), Box<dyn std::error::Error>> {
    let model_path = PathBuf::from(
        std::env::var("DP2_TEST_MODEL")
            .expect("DP2_TEST_MODEL must point to the Depth Pro 2 ONNX model"),
    );
    let video_path = PathBuf::from(
        std::env::var("DP2_TEST_VIDEO").expect("DP2_TEST_VIDEO must point to a test video file"),
    );
    let ort_dylib =
        std::env::var("ORT_DYLIB_PATH").expect("ORT_DYLIB_PATH must point to libonnxruntime.so");

    let dims = Dimensions::new(FRAME_WIDTH, FRAME_HEIGHT)?;
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), REMOTE_NAME)?;

    let varlink_socket = runtime_dir.path().join("uk.org.orangesquash.dp2");
    let connection = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let mut changes = connection.subscribe();
    let video = connection.publish_video(
        PipeWireSinkConfig::new(SOURCE_NODE, "Integration Test Video Camera", dims),
        &video_path,
        &GstVideoPlayer,
    )?;
    assert_eq!(video.name.as_str(), SOURCE_NODE);
    let first_source_frame = {
        let mut capture = connection
            .open_capture(PipeWireSourceConfig::new(SourceTarget::named(SOURCE_NODE)?))?;
        capture
            .next_frame()?
            .expect("the published video ended before its first frame")
    };

    let mut dp2_child =
        spawn_dp2_daemon(runtime_dir.path(), &model_path, &ort_dylib, &varlink_socket)?;
    assert_varlink_introspection(&varlink_socket)?;
    wait_for_camera(&connection, &mut changes, SINK_NODE).await;

    let mut consumer =
        connection.open_capture(PipeWireSourceConfig::new(SourceTarget::named(SINK_NODE)?))?;

    verify_depth_and_hot_swap(&varlink_socket, &mut consumer, &first_source_frame, dims).await?;

    let exit_status = dp2_child.0.wait()?;
    assert!(
        exit_status.success(),
        "dp2 exited with non-zero status: {exit_status}"
    );
    Ok(())
}
