// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Tests of [`PipeWireConnection`] against an isolated PipeWire daemon and
//! WirePlumber, which must be installed. Run them with
//! `cargo test -p dp2-pipewire --test connection -- --ignored`.
#![cfg(target_os = "linux")]

use std::{
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use assert_matches::assert_matches;
use dp2_core::{
    ChangeSubscription, Dimensions, FrameRate, PixelFormat, SourceError, SourceKind, SourceName,
    SourceStop, SourceTarget, VideoDeviceDescriptor, VideoFrame, VideoSink, VideoSource,
};
use dp2_pipewire::{
    PipeWireConnection, PipeWireError, PipeWireSinkConfig, PipeWireSourceConfig, Playback,
    PlaybackCallback, PlaybackEvent, VideoPlayer,
};
use pretty_assertions::assert_eq;

const REMOTE_NAME: &str = "pipewire-dp2-connection-test";

/// Turns off WirePlumber's device monitors, so the tests see only the nodes
/// that they create, and WirePlumber does not spend its start-up probing the
/// host's sound cards, cameras and Bluetooth adapters.
const WIREPLUMBER_CONFIG: &str = "wireplumber.profiles = {
  main = {
    monitor.alsa = disabled
    monitor.alsa-midi = disabled
    monitor.bluez = disabled
    monitor.bluez-midi = disabled
    monitor.v4l2 = disabled
    monitor.libcamera = disabled
  }
}
";

/// Kills the child process when dropped.
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A PipeWire daemon and WirePlumber that keep their socket, configuration and
/// state in one temporary directory, so they share nothing with the user's
/// session.
struct IsolatedPipeWire {
    _wireplumber: ChildGuard,
    _pipewire: ChildGuard,
    remote: String,
}

fn isolated(command: &str, dir: &Path) -> Command {
    let mut command = Command::new(command);
    command
        .env("XDG_RUNTIME_DIR", dir)
        .env("PIPEWIRE_RUNTIME_DIR", dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("XDG_STATE_HOME", dir.join("state"))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
}

fn start_pipewire(runtime_dir: &Path) -> Result<IsolatedPipeWire, Box<dyn std::error::Error>> {
    let pipewire = ChildGuard(
        isolated("pipewire", runtime_dir)
            .env("PIPEWIRE_CORE", REMOTE_NAME)
            .spawn()?,
    );
    let socket = runtime_dir.join(REMOTE_NAME);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !socket.exists() {
        assert!(
            Instant::now() < deadline,
            "the PipeWire socket did not appear"
        );
        thread::sleep(Duration::from_millis(20));
    }
    let config = runtime_dir.join("config/wireplumber/wireplumber.conf.d");
    std::fs::create_dir_all(&config)?;
    std::fs::write(config.join("90-dp2-tests.conf"), WIREPLUMBER_CONFIG)?;
    let wireplumber = ChildGuard(
        isolated("wireplumber", runtime_dir)
            .env("PIPEWIRE_REMOTE", REMOTE_NAME)
            .spawn()?,
    );
    wait_for_wireplumber(runtime_dir)?;
    Ok(IsolatedPipeWire {
        _wireplumber: wireplumber,
        _pipewire: pipewire,
        remote: socket.to_string_lossy().into_owned(),
    })
}

/// Waits until WirePlumber has created its `default` metadata, which it does
/// once it manages the graph. Until then, nothing links a capture stream to
/// its camera.
fn wait_for_wireplumber(runtime_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut monitor = ChildGuard(
        isolated("pw-metadata", runtime_dir)
            .env("PIPEWIRE_REMOTE", REMOTE_NAME)
            .args(["--monitor", "--name", "default"])
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let stdout = monitor.0.stdout.take().ok_or("pw-metadata has no output")?;
    let (found_tx, found_rx) = mpsc::channel();
    thread::spawn(move || {
        let found = BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
            .any(|line| line.starts_with("Found \"default\" metadata"));
        let _ = found_tx.send(found);
    });
    match found_rx.recv_timeout(Duration::from_secs(30)) {
        Ok(true) => Ok(()),
        _ => Err("WirePlumber did not create its default metadata".into()),
    }
}

/// Waits for changes until `condition` returns true, for at most five seconds,
/// and returns the last result of `condition`.
fn wait_until(changes: &ChangeSubscription, condition: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut changes = changes.clone();
    loop {
        if condition() {
            return true;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        let (changed_tx, changed_rx) = mpsc::channel();
        let mut waiter = changes.clone();
        thread::spawn(move || {
            futures_executor::block_on(waiter.changed());
            let _ = changed_tx.send(waiter);
        });
        match changed_rx.recv_timeout(remaining) {
            Ok(seen) => changes = seen,
            Err(_) => return condition(),
        }
    }
}

fn camera_names(connection: &PipeWireConnection) -> Vec<String> {
    connection
        .cameras()
        .into_iter()
        .map(|camera: VideoDeviceDescriptor| camera.name.to_string())
        .collect()
}

/// A player that sends a grey frame every 10 milliseconds, as a 100 fps video
/// does, until its playback drops. Like a GStreamer pipeline going to `NULL`,
/// dropping the playback waits for the frame thread, which sends one last
/// frame before it stops.
struct GreyPlayer;

impl VideoPlayer for GreyPlayer {
    fn play(
        &self,
        _path: &Path,
        dimensions: Dimensions,
        mut on_event: PlaybackCallback,
    ) -> Result<Playback, PipeWireError> {
        let (stop, stopped) = mpsc::channel::<()>();
        let bytes = dimensions.pixel_count() * PixelFormat::Rgba8.bytes_per_pixel();
        let grey = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, vec![0x80; bytes])?;
        let frames = thread::spawn(move || {
            while stopped.recv_timeout(Duration::from_millis(10))
                == Err(mpsc::RecvTimeoutError::Timeout)
            {
                on_event(PlaybackEvent::Frame(grey.clone()));
            }
            on_event(PlaybackEvent::Frame(grey));
        });
        Ok(Playback::new(
            FrameRate::new(100, 1).expect("100 fps is a valid rate"),
            Stopper {
                stop,
                worker: Some(frames),
            },
        ))
    }
}

/// Stops a worker thread and waits for it when dropped.
struct Stopper {
    stop: mpsc::Sender<()>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for Stopper {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn frame(dimensions: Dimensions) -> Result<VideoFrame, Box<dyn std::error::Error>> {
    let bytes = dimensions.pixel_count() * PixelFormat::Rgba8.bytes_per_pixel();
    Ok(VideoFrame::packed(
        dimensions,
        PixelFormat::Rgba8,
        0,
        1,
        vec![0x80; bytes],
    )?)
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn cameras_follow_the_graph_and_leave_out_the_connections_own_nodes()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path())?;
    let dimensions = Dimensions::new(64, 48)?;
    let watcher = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let publisher = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let changes = watcher.subscribe();

    let camera = publisher.open_output(PipeWireSinkConfig::new(
        "test-camera",
        "Test Camera",
        dimensions,
    ))?;
    let appeared = wait_until(&changes, || camera_names(&watcher) == ["test-camera"]);
    let own_view = camera_names(&publisher);
    drop(camera);
    let disappeared = wait_until(&changes, || camera_names(&watcher).is_empty());

    assert_eq!(
        (appeared, own_view, disappeared),
        (true, Vec::<String>::new(), true)
    );
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn a_capture_receives_frames_and_fails_when_its_camera_goes()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path())?;
    let dimensions = Dimensions::new(64, 48)?;
    let consumer = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let producer = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let changes = consumer.subscribe();

    let mut camera = producer.open_output(PipeWireSinkConfig::new(
        "test-camera",
        "Test Camera",
        dimensions,
    ))?;
    assert!(wait_until(&changes, || camera_names(&consumer) == ["test-camera"]));
    let mut capture = consumer.open_capture(PipeWireSourceConfig::new(SourceTarget::named(
        "test-camera",
    )))?;

    let published = frame(dimensions)?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let received = loop {
        camera.publish_frame(&published)?;
        if let Some(frame) = capture.recv_frame_timeout(Duration::from_millis(100))? {
            break Some(frame);
        }
        if Instant::now() > deadline {
            break None;
        }
    };
    let rate = capture.frame_rate();
    drop(camera);
    let (ended_tx, ended_rx) = mpsc::channel();
    let reader = thread::spawn(move || {
        let ended = loop {
            match capture.next_frame() {
                Ok(Some(_)) => {}
                other => break other.map(|_| ()),
            }
        };
        let _ = ended_tx.send(ended);
    });
    let ended = ended_rx.recv_timeout(Duration::from_secs(10));
    if ended.is_ok() {
        reader.join().map_err(|_| "the reader thread panicked")?;
    }

    assert_eq!(
        (
            received.map(|frame| (frame.dimensions(), frame.format())),
            rate
        ),
        (
            Some((dimensions, PixelFormat::Rgba8)),
            FrameRate::new(30, 1)
        )
    );
    // If a process cycle runs while PipeWire removes the camera's buffers,
    // the stream fails with PipeWire's own error before the camera's node is
    // removed. Either way, the capture ends with an error.
    assert_matches!(
        ended,
        Ok(Err(SourceError::Disconnected | SourceError::Backend(_)))
    );
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn a_stop_request_wakes_a_capture_that_is_waiting_for_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path())?;
    let consumer = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let producer = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let changes = consumer.subscribe();
    let _camera = producer.open_output(PipeWireSinkConfig::new(
        "test-camera",
        "Test Camera",
        Dimensions::new(64, 48)?,
    ))?;
    assert!(wait_until(&changes, || camera_names(&consumer) == ["test-camera"]));
    let stop = SourceStop::new();
    let mut capture = consumer
        .open_capture(PipeWireSourceConfig::new(SourceTarget::named(
            "test-camera",
        )))?
        .with_stop(stop.clone());

    let (ended_tx, ended_rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = ended_tx.send(capture.next_frame().map_err(|err| err.to_string()));
    });
    stop.request();

    assert_eq!(ended_rx.recv_timeout(Duration::from_secs(1)), Ok(Ok(None)));
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn published_videos_loop_until_they_are_removed() -> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path())?;
    let dimensions = Dimensions::new(64, 48)?;
    let publisher = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let watcher = PipeWireConnection::connect(Some(&pipewire.remote))?;
    let changes = watcher.subscribe();
    let config = || PipeWireSinkConfig::new("dp2-video-clip", "clip.webm", dimensions);

    let first = publisher.publish_video(config(), Path::new("/tmp/clip.webm"), &GreyPlayer)?;
    let second = publisher.publish_video(config(), Path::new("/tmp/clip.webm"), &GreyPlayer)?;
    let both_visible = wait_until(&changes, || {
        camera_names(&watcher) == ["dp2-video-clip", "dp2-video-clip-2"]
    });
    let mut capture = watcher.open_capture(PipeWireSourceConfig::new(SourceTarget::named(
        first.name.clone(),
    )))?;
    let received = capture.recv_frame_timeout(Duration::from_secs(5))?;
    drop(capture);
    publisher.remove_video(&first.name)?;
    let one_left = wait_until(&changes, || camera_names(&watcher) == ["dp2-video-clip-2"]);
    let unknown = publisher.remove_video(&first.name);

    assert_eq!(
        (
            (first.name, second.name.clone(), second.kind.clone()),
            both_visible,
            received.map(|frame| frame.dimensions()),
            one_left,
            publisher
                .videos()
                .into_iter()
                .map(|video| video.name)
                .collect::<Vec<_>>(),
        ),
        (
            (
                SourceName::new("dp2-video-clip"),
                SourceName::new("dp2-video-clip-2"),
                SourceKind::ImportedVideo {
                    path: "/tmp/clip.webm".into()
                }
            ),
            true,
            Some(dimensions),
            true,
            vec![SourceName::new("dp2-video-clip-2")],
        )
    );
    assert_matches!(unknown, Err(PipeWireError::UnknownVideo(name)) if name.as_str() == "dp2-video-clip");
    Ok(())
}
