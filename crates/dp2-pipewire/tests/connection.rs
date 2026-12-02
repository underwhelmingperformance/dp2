// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Tests of [`PipeWireConnection`] against an isolated PipeWire daemon and
//! WirePlumber, which must be installed. Run them with
//! `cargo test -p dp2-pipewire --test connection -- --ignored`.
#![cfg(target_os = "linux")]

mod support;

use std::{
    cell::{Cell, OnceCell},
    fs::File,
    os::{
        fd::{AsFd, BorrowedFd},
        unix::fs::FileExt,
    },
    path::Path,
    rc::Rc,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use assert_matches::assert_matches;
use dp2_core::{
    CameraDemand, CaptureFormat, CapturedFrame, ChangeSubscription, CpuImporter, Dimensions,
    DmaBufPlane, ErrorCause, FrameImport, FrameImporter, FrameRate, ImportError, OutputKind,
    OutputMemory, OutputMemoryAllocator, PendingWrite, PixelFormat, SourceError, SourceKind,
    SourceName, SourceStop, SourceTarget, VideoDeviceDescriptor, VideoFrame, VideoSink,
    VideoSource,
};
use dp2_gpu::{GpuImporter, GpuPolicy, LazyGpuContext};
use dp2_pipewire::{
    PipeWireConnection, PipeWireError, PipeWireSinkConfig, PipeWireSourceConfig, PipeWireVideoSink,
    PipeWireVideoSource, Playback, PlaybackCallback, PlaybackEvent, VideoPlayer,
};
use pipewire as pw;
use pretty_assertions::assert_eq;
use rstest::rstest;
use support::start_pipewire;

const REMOTE_NAME: &str = "pipewire-dp2-connection-test";

/// Waits for changes until `condition` returns true.
fn wait_until(changes: &ChangeSubscription, condition: impl Fn() -> bool) {
    let mut changes = changes.clone();
    while !condition() {
        futures_executor::block_on(changes.changed());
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

/// A camera that publishes a grey frame every 10 milliseconds, as a 100 fps
/// camera does, until it drops.
fn start_camera(
    connection: &PipeWireConnection,
    dimensions: Dimensions,
) -> Result<Stopper, Box<dyn std::error::Error>> {
    let mut output = connection.open_output(PipeWireSinkConfig::new(
        "test-camera",
        "Test Camera",
        dimensions,
    ))?;
    let grey = frame(dimensions)?;
    let (stop, stopped) = mpsc::channel::<()>();
    let publisher = thread::spawn(move || {
        while stopped.recv_timeout(Duration::from_millis(10))
            == Err(mpsc::RecvTimeoutError::Timeout)
        {
            if output.publish_frame(&grey).is_err() {
                return;
            }
        }
    });
    Ok(Stopper {
        stop,
        worker: Some(publisher),
    })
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
    let pipewire = start_pipewire(runtime_dir.path(), REMOTE_NAME)?;
    let dimensions = Dimensions::new(64, 48)?;
    let watcher = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let publisher = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let changes = watcher.subscribe();

    let camera = publisher.open_output(PipeWireSinkConfig::new(
        "test-camera",
        "Test Camera",
        dimensions,
    ))?;
    wait_until(&changes, || camera_names(&watcher) == ["test-camera"]);
    let own_view = camera_names(&publisher);
    drop(camera);
    wait_until(&changes, || camera_names(&watcher).is_empty());

    assert_eq!(own_view, Vec::<String>::new());
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn a_capture_receives_frames_and_fails_when_its_camera_goes()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), REMOTE_NAME)?;
    let dimensions = Dimensions::new(64, 48)?;
    let consumer = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let producer = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let changes = consumer.subscribe();

    let camera = start_camera(&producer, dimensions)?;
    wait_until(&changes, || camera_names(&consumer) == ["test-camera"]);
    let mut capture = consumer.open_capture(PipeWireSourceConfig::new(SourceTarget::named(
        "test-camera",
    )?))?;

    let received = capture.next_frame()?;
    let rate = capture.frame_rate();
    drop(camera);
    let ended = loop {
        match capture.next_frame() {
            Ok(Some(_)) => {}
            other => break other.map(|_| ()),
        }
    };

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
        Err(SourceError::Disconnected | SourceError::Backend(_))
    );
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn a_camera_reports_its_reader_and_sends_no_frame_that_it_forgot()
-> Result<(), Box<dyn std::error::Error>> {
    const CAMERA: &str = "test-camera-demand";
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), REMOTE_NAME)?;
    let dimensions = Dimensions::new(64, 48)?;
    let bytes = dimensions.pixel_count() * PixelFormat::Rgba8.bytes_per_pixel();
    let shade =
        |value| VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, vec![value; bytes]);
    let consumer = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let producer = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let cameras = consumer.subscribe();
    let demand = CameraDemand::default();
    let readers = demand.subscribe();
    let mut camera = producer.open_output_with_demand(
        PipeWireSinkConfig::new(CAMERA, "Test Camera", dimensions),
        demand.clone(),
    )?;
    wait_until(&cameras, || camera_names(&consumer) == [CAMERA]);
    camera.publish_frame(&shade(0x80)?)?;
    camera.forget_frame();
    let unread = demand.is_reading();

    let mut capture =
        consumer.open_capture(PipeWireSourceConfig::new(SourceTarget::named(CAMERA)?))?;
    wait_until(&readers, || demand.is_reading());
    camera.publish_frame(&shade(0x40)?)?;
    let first = capture
        .next_frame()?
        .map(|frame| frame.data().map(|data| data.first().copied()))
        .transpose()?;
    drop(capture);
    wait_until(&readers, || !demand.is_reading());

    assert_eq!((unread, first), (false, Some(Some(0x40))));
    Ok(())
}

/// Waits for a node to enter the running state on the isolated graph.
fn wait_for_running_node(
    remote: &str,
    node_name: &str,
    timeout: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let props = pw::properties::properties! { *pw::keys::REMOTE_NAME => remote };
    let core = context.connect_rc(Some(props))?;
    let registry = core.get_registry_rc()?;
    let running = Rc::new(Cell::new(false));
    let _listener = registry
        .add_listener_local()
        .global({
            let registry = registry.clone();
            let mainloop = mainloop.clone();
            let running = Rc::clone(&running);
            let name = node_name.to_owned();
            let observed = OnceCell::new();
            move |global| {
                if observed.get().is_some()
                    || global.type_ != pw::types::ObjectType::Node
                    || global
                        .props
                        .and_then(|props| props.get(*pw::keys::NODE_NAME))
                        != Some(name.as_str())
                {
                    return;
                }
                let Ok(node) = registry.bind::<pw::node::Node, _>(global) else {
                    return;
                };
                let listener = node
                    .add_listener_local()
                    .info({
                        let mainloop = mainloop.clone();
                        let running = Rc::clone(&running);
                        move |info| {
                            if matches!(info.state(), pw::node::NodeState::Running) {
                                running.set(true);
                                mainloop.quit();
                            }
                        }
                    })
                    .register();
                let _ = observed.set((listener, node));
            }
        })
        .register();
    let timer = mainloop.loop_().add_timer({
        let mainloop = mainloop.clone();
        move |_| mainloop.quit()
    });
    timer.update_timer(Some(timeout), None).into_sync_result()?;
    mainloop.run();
    if running.get() {
        return Ok(());
    }
    Err(format!("PipeWire node {node_name} did not start").into())
}

#[derive(Clone)]
struct DeferredWrite {
    waiting: mpsc::SyncSender<()>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    buffer_dropped: Option<mpsc::Sender<()>>,
    waited_on_pipewire: Arc<AtomicBool>,
}

impl DeferredWrite {
    fn finish(&self) {
        let (finished, changed) = &*self.finished;
        *finished.lock().expect("write state is available") = true;
        changed.notify_all();
    }
}

impl PendingWrite for DeferredWrite {
    fn sync_file(&mut self) -> Result<Option<BorrowedFd<'_>>, ErrorCause> {
        Ok(None)
    }

    fn wait(&self, timeout: Duration) -> Result<bool, ErrorCause> {
        let (finished, changed) = &*self.finished;
        let finished = finished.lock().expect("write state is available");
        if timeout.is_zero() || *finished {
            return Ok(*finished);
        }
        if thread::current().name() == Some("dp2-pipewire") {
            self.waited_on_pipewire.store(true, Ordering::Relaxed);
        }
        let _ = self.waiting.try_send(());
        let (finished, _) = changed
            .wait_timeout_while(finished, timeout, |finished| !*finished)
            .expect("write state is available");
        Ok(*finished)
    }
}

struct DeferredMemory {
    file: File,
    len: usize,
    write: DeferredWrite,
    written: AtomicBool,
}

impl Drop for DeferredMemory {
    fn drop(&mut self) {
        if *self.written.get_mut()
            && let Some(dropped) = &self.write.buffer_dropped
        {
            let _ = dropped.send(());
        }
    }
}

impl OutputMemory for DeferredMemory {
    fn fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }

    fn kind(&self) -> OutputKind {
        OutputKind::MemFd
    }

    fn len(&self) -> usize {
        self.len
    }

    fn write_with(&self, _write: &mut dyn FnMut(&mut [u8])) {
        panic!("the test submits a deferred write");
    }

    fn write_on_device(
        &self,
        _frame: &VideoFrame,
        _dimensions: Dimensions,
        _format: PixelFormat,
        _stride: usize,
    ) -> Result<Option<Box<dyn PendingWrite>>, ErrorCause> {
        self.written.store(true, Ordering::Relaxed);
        Ok(Some(Box::new(self.write.clone())))
    }
}

impl OutputMemoryAllocator for DeferredWrite {
    fn allocate(&self, kind: OutputKind, _name: &str, len: usize) -> Option<Box<dyn OutputMemory>> {
        if kind != OutputKind::MemFd {
            return None;
        }
        let file = tempfile::tempfile().expect("create a file for the output buffer");
        file.write_all_at(&vec![0x80; len], 0)
            .expect("fill the output buffer");
        Some(Box::new(DeferredMemory {
            file,
            len,
            write: self.clone(),
            written: AtomicBool::new(false),
        }))
    }
}

struct GatedDmaBufFallback {
    importer: Arc<GpuImporter>,
    plane: File,
    entered: mpsc::Sender<()>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl FrameImporter for GatedDmaBufFallback {
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
        CpuImporter.import(frame)
    }

    fn prepare_import(
        self: Arc<Self>,
        frame: &CapturedFrame<'_>,
    ) -> Result<FrameImport, ImportError> {
        let dimensions = frame.dimensions();
        let captured = CapturedFrame::from_dma_buf(
            dimensions,
            CaptureFormat::Yuy2,
            DmaBufPlane::new(self.plane.as_fd(), 0, dimensions.pixel_count() * 2),
            0,
            frame.timestamp_ns(),
            frame.sequence(),
        );
        let import = Arc::clone(&self.importer).prepare_import(&captured);
        let gate = move || {
            let _ = self.entered.send(());
            let _ = self.release.lock().expect("lock the fallback gate").recv();
        };

        match import {
            Ok(FrameImport::Pending(wait)) => Ok(FrameImport::Pending(Box::new(move || {
                gate();
                wait()
            }))),
            import => {
                gate();
                import
            }
        }
    }
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn a_dma_buf_cpu_fallback_leaves_the_pipewire_thread_free() -> Result<(), Box<dyn std::error::Error>>
{
    const TIMEOUT: Duration = Duration::from_secs(5);
    const CAMERA: &str = "test-camera-fallback-async";
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), "pipewire-fallback-async")?;
    let remote = pipewire.remote.to_string_lossy();
    let producer = PipeWireConnection::connect(Some(&remote))?;
    let dimensions = Dimensions::new(64, 48)?;
    // A regular file passes the size check and fails the DMA-BUF sync ioctl.
    let plane = tempfile::tempfile()?;
    plane.set_len((dimensions.pixel_count() * 2).try_into()?)?;
    let (entered, entering) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let consumer = PipeWireConnection::connect_with(
        Some(&remote),
        Arc::new(GatedDmaBufFallback {
            importer: Arc::new(GpuImporter::new(Arc::new(LazyGpuContext::new(
                GpuPolicy::Off,
            )))),
            plane,
            entered,
            release: Mutex::new(released),
        }),
    )?;
    let changes = consumer.subscribe();
    let mut camera =
        producer.open_output(PipeWireSinkConfig::new(CAMERA, "Test Camera", dimensions))?;
    wait_until(&changes, || camera_names(&consumer) == [CAMERA]);
    let mut config = PipeWireSourceConfig::new(SourceTarget::named(CAMERA)?);
    config.stream_name = "test-capture-fallback-async".into();
    let _capture = consumer.open_capture(config)?;
    wait_for_running_node(&remote, CAMERA, TIMEOUT)?;

    camera.publish_frame(&frame(dimensions)?)?;
    if let Err(err) = entering.recv_timeout(TIMEOUT) {
        drop(release);
        return Err(err.into());
    }
    let (opened, opening) = mpsc::channel();
    let probe = thread::spawn(move || {
        let result = consumer.open_output(PipeWireSinkConfig::new(
            "test-probe-fallback-async",
            "Test Probe",
            dimensions,
        ));
        let _ = opened.send(result.map(drop));
    });
    let result = opening.recv_timeout(TIMEOUT);
    drop(release);
    probe.join().expect("the output probe returns");

    result.expect("the PipeWire thread opens another output while the fallback is pending")?;
    Ok(())
}

struct GatedImporter {
    entered: mpsc::Sender<()>,
    ready: mpsc::Sender<u64>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl FrameImporter for GatedImporter {
    fn import(&self, frame: &CapturedFrame<'_>) -> Result<VideoFrame, ImportError> {
        CpuImporter.import(frame)
    }

    fn prepare_import(
        self: Arc<Self>,
        frame: &CapturedFrame<'_>,
    ) -> Result<FrameImport, ImportError> {
        let frame = self.import(frame)?;
        if frame.sequence() > 1 {
            let _ = self.ready.send(frame.sequence());
            return Ok(FrameImport::Ready(frame));
        }
        Ok(FrameImport::Pending(Box::new(move || {
            let _ = self.entered.send(());
            let _ = self.release.lock().expect("lock the import gate").recv();
            Ok(FrameImport::Ready(frame))
        })))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaptureCase {
    Control,
    Deliver,
    Close,
}

fn open_gated_capture(
    consumer: &PipeWireConnection,
    producer: &PipeWireConnection,
    remote: &str,
    dimensions: Dimensions,
    timeout: Duration,
) -> Result<(PipeWireVideoSink, PipeWireVideoSource), Box<dyn std::error::Error>> {
    const INPUT: &str = "test-input-async-import";
    let input = consumer.open_output(PipeWireSinkConfig::new(INPUT, "Test Input", dimensions))?;
    let mut config = PipeWireSourceConfig::new(SourceTarget::named(INPUT)?);
    config.stream_name = "test-gated-capture-async-import".into();
    let capture = producer.open_capture(config)?;
    wait_for_running_node(remote, INPUT, timeout)?;
    Ok((input, capture))
}

fn close_gated_capture(
    (input, capture): (PipeWireVideoSink, PipeWireVideoSource),
    release: mpsc::Sender<()>,
    timeout: Duration,
) -> Result<(), mpsc::RecvTimeoutError> {
    let (done, finished) = mpsc::channel();
    let closer = thread::spawn(move || {
        drop(capture);
        let _ = done.send(());
        drop(input);
    });
    let result = finished.recv_timeout(timeout);
    drop(release);
    closer.join().expect("capture close returns");
    result
}

fn check_import_order(
    capture: PipeWireVideoSource,
    expected: &VideoFrame,
    timeout: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let stop = SourceStop::new();
    let mut capture = capture.with_stop(stop.clone());
    let (frame_tx, frame_rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        for _ in 0..2 {
            let _ = frame_tx.send(capture.next_frame());
        }
    });
    let imported = [
        frame_rx.recv_timeout(timeout),
        frame_rx.recv_timeout(timeout),
    ];
    stop.request();
    worker.join().expect("the import reader returns");
    let [first, second] = imported;
    let first = first??.expect("the pending import reaches the capture");
    let second = second??.expect("the ready import reaches the capture");
    let summary = |frame: &VideoFrame| -> Result<_, dp2_core::FrameError> {
        Ok((
            frame.sequence(),
            frame.dimensions(),
            frame.format(),
            frame.data()?.to_vec(),
        ))
    };
    let (_, dimensions, format, pixels) = summary(expected)?;
    assert_eq!(
        [summary(&first)?, summary(&second)?],
        [1, 2].map(|sequence| (sequence, dimensions, format, pixels.clone()))
    );
    Ok(())
}

#[rstest]
#[case::no_capture(CaptureCase::Control)]
#[case::pending_import(CaptureCase::Deliver)]
#[case::close_with_pending_import(CaptureCase::Close)]
#[ignore = "requires pipewire and wireplumber"]
fn a_deferred_output_reaches_the_consumer_after_the_last_publication(
    #[case] capture_case: CaptureCase,
) -> Result<(), Box<dyn std::error::Error>> {
    const TIMEOUT: Duration = Duration::from_secs(5);
    const CAMERA: &str = "test-camera-async-import";
    const CAPTURE: &str = "test-capture-async-import";
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), "pipewire-async-import")?;
    let remote = pipewire.remote.to_string_lossy();
    let consumer = PipeWireConnection::connect(Some(&remote))?;
    let (entered, importing) = mpsc::channel();
    let (ready, next_ready) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let importer: Arc<dyn FrameImporter> = if capture_case == CaptureCase::Control {
        Arc::new(CpuImporter)
    } else {
        Arc::new(GatedImporter {
            entered,
            ready,
            release: Mutex::new(released),
        })
    };
    let (waiting, waiter_started) = mpsc::sync_channel(1);
    let write = DeferredWrite {
        waiting,
        finished: Arc::default(),
        buffer_dropped: None,
        waited_on_pipewire: Arc::default(),
    };
    let producer = PipeWireConnection::connect_with_outputs(
        Some(&remote),
        importer,
        Some(Arc::new(write.clone())),
    )?;
    let dimensions = Dimensions::new(64, 48)?;
    let changes = consumer.subscribe();
    let mut camera =
        producer.open_output(PipeWireSinkConfig::new(CAMERA, "Test Camera", dimensions))?;
    wait_until(&changes, || camera_names(&consumer) == [CAMERA]);

    let stop = SourceStop::new();
    let mut config = PipeWireSourceConfig::new(SourceTarget::named(CAMERA)?);
    config.stream_name = CAPTURE.into();
    let mut capture = consumer.open_capture(config)?.with_stop(stop.clone());
    wait_for_running_node(&remote, CAMERA, TIMEOUT)?;

    let mut input = if capture_case == CaptureCase::Control {
        None
    } else {
        Some(open_gated_capture(
            &consumer, &producer, &remote, dimensions, TIMEOUT,
        )?)
    };

    let expected = frame(dimensions)?;
    let (frame_tx, frame_rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        let _ = frame_tx.send(capture.next_frame());
    });

    let delivery = (|| -> Result<_, Box<dyn std::error::Error>> {
        if let Some((input, _)) = input.as_mut() {
            input.publish_frame(&expected)?;
            importing.recv_timeout(TIMEOUT)?;
            if capture_case == CaptureCase::Deliver {
                input.publish_frame(&expected)?;
                next_ready.recv_timeout(TIMEOUT)?;
            }
        }
        camera.publish_frame(&expected)?;
        let waiting = waiter_started.recv_timeout(TIMEOUT);
        write.finish();
        Ok((
            waiting,
            waiting.and_then(|()| frame_rx.recv_timeout(TIMEOUT)),
        ))
    })();
    let closed = if capture_case == CaptureCase::Close {
        close_gated_capture(
            input.take().expect("the gated capture is open"),
            release,
            TIMEOUT,
        )
    } else {
        drop(release);
        Ok(())
    };
    stop.request();
    worker.join().expect("capture worker returns");

    let (waiting, received) = delivery?;
    waiting.expect("the output waiter observes the pending write");
    closed.expect("the capture closes before the import finishes");
    let received = received
        .expect("the consumer receives the completed write without another publication")
        .expect("capture succeeds")
        .expect("capture has a frame");
    assert_eq!(
        (received.dimensions(), received.format(), received.data()?),
        (expected.dimensions(), expected.format(), expected.data()?)
    );
    if let Some((_input, capture)) = input {
        check_import_order(capture, &expected, TIMEOUT)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn closing_an_output_keeps_its_pending_buffer_until_the_fence_signals()
-> Result<(), Box<dyn std::error::Error>> {
    const TIMEOUT: Duration = Duration::from_secs(5);
    const CAMERA: &str = "test-camera-pw-followups";
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), "pipewire-pw-followups")?;
    let remote = pipewire.remote.to_string_lossy();
    let (waiting, waiter_started) = mpsc::sync_channel(1);
    let (buffer_dropped, dropped) = mpsc::channel();
    let write = DeferredWrite {
        waiting,
        finished: Arc::default(),
        buffer_dropped: Some(buffer_dropped),
        waited_on_pipewire: Arc::default(),
    };
    let producer = PipeWireConnection::connect_with_outputs(
        Some(&remote),
        Arc::new(CpuImporter),
        Some(Arc::new(write.clone())),
    )?;
    let consumer = PipeWireConnection::connect(Some(&remote))?;
    let dimensions = Dimensions::new(64, 48)?;
    let changes = consumer.subscribe();
    let mut camera =
        producer.open_output(PipeWireSinkConfig::new(CAMERA, "Test Camera", dimensions))?;
    wait_until(&changes, || camera_names(&consumer) == [CAMERA]);
    let mut config = PipeWireSourceConfig::new(SourceTarget::named(CAMERA)?);
    config.stream_name = "test-capture-pw-followups".into();
    let _capture = consumer.open_capture(config)?;
    wait_for_running_node(&remote, CAMERA, TIMEOUT)?;

    camera.publish_frame(&frame(dimensions)?)?;
    let waiting = waiter_started.recv_timeout(TIMEOUT);
    let (closed, done) = mpsc::channel();
    let worker = thread::spawn(move || {
        drop(camera);
        let _ = closed.send(());
    });
    let closed_before_signal = done.recv_timeout(TIMEOUT);
    let dropped_before_signal = dropped.try_recv();
    let waited_on_pipewire = write.waited_on_pipewire.load(Ordering::Relaxed);
    write.finish();
    worker.join().expect("output close returns");

    waiting.expect("the output waiter observes the pending write");
    assert_eq!(
        (
            closed_before_signal,
            dropped_before_signal,
            waited_on_pipewire
        ),
        (Ok(()), Err(mpsc::TryRecvError::Empty), false)
    );
    dropped.recv_timeout(TIMEOUT)?;
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn a_stop_request_wakes_a_capture_that_is_waiting_for_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), REMOTE_NAME)?;
    let consumer = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let producer = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let changes = consumer.subscribe();
    let _camera = producer.open_output(PipeWireSinkConfig::new(
        "test-camera",
        "Test Camera",
        Dimensions::new(64, 48)?,
    ))?;
    wait_until(&changes, || camera_names(&consumer) == ["test-camera"]);
    let stop = SourceStop::new();
    let mut capture = consumer
        .open_capture(PipeWireSourceConfig::new(SourceTarget::named(
            "test-camera",
        )?))?
        .with_stop(stop.clone());

    let (ended_tx, ended_rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = ended_tx.send(capture.next_frame().map_err(|err| err.to_string()));
    });
    stop.request();

    assert_eq!(ended_rx.recv(), Ok(Ok(None)));
    Ok(())
}

#[test]
#[ignore = "requires pipewire and wireplumber"]
fn published_videos_loop_until_they_are_removed() -> Result<(), Box<dyn std::error::Error>> {
    let runtime_dir = tempfile::tempdir()?;
    let pipewire = start_pipewire(runtime_dir.path(), REMOTE_NAME)?;
    let dimensions = Dimensions::new(64, 48)?;
    let publisher = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let watcher = PipeWireConnection::connect(Some(&pipewire.remote.to_string_lossy()))?;
    let changes = watcher.subscribe();
    let config = || PipeWireSinkConfig::new("dp2-video-clip", "clip.webm", dimensions);

    let first = publisher.publish_video(config(), Path::new("/tmp/clip.webm"), &GreyPlayer)?;
    let second = publisher.publish_video(config(), Path::new("/tmp/clip.webm"), &GreyPlayer)?;
    wait_until(&changes, || {
        camera_names(&watcher) == ["dp2-video-clip", "dp2-video-clip-2"]
    });
    let mut capture = watcher.open_capture(PipeWireSourceConfig::new(SourceTarget::Named(
        first.name.clone(),
    )))?;
    let received = capture.next_frame()?;
    drop(capture);
    publisher.remove_video(&first.name)?;
    wait_until(&changes, || camera_names(&watcher) == ["dp2-video-clip-2"]);
    let unknown = publisher.remove_video(&first.name);

    assert_eq!(
        (
            (first.name, second.name.clone(), second.kind.clone()),
            received.map(|frame| frame.dimensions()),
            publisher
                .videos()
                .into_iter()
                .map(|video| video.name)
                .collect::<Vec<_>>(),
        ),
        (
            (
                SourceName::new("dp2-video-clip")?,
                SourceName::new("dp2-video-clip-2")?,
                SourceKind::ImportedVideo {
                    path: "/tmp/clip.webm".into()
                }
            ),
            Some(dimensions),
            vec![SourceName::new("dp2-video-clip-2")?],
        )
    );
    assert_matches!(unknown, Err(PipeWireError::UnknownVideo(name)) if name.as_str() == "dp2-video-clip");
    Ok(())
}
