// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
    sync::{Arc, Mutex, atomic::AtomicBool},
    thread::{self, JoinHandle},
};

use crossbeam_channel::{Sender, bounded};
use dp2_core::{ChangeSubscription, SinkInfo, SourceInfo, VideoDeviceDescriptor, VideoFrame};
use pipewire as pw;
use pw::{loop_::Timeout, properties::PropertiesBox};
use tracing::{debug, warn};

use super::{
    PipeWireVideoSink, PipeWireVideoSource,
    cameras::CameraList,
    capture::{self, Capture, FrameMessage},
    output::{self, Output},
};
use crate::{PipeWireError, PipeWireSinkConfig, PipeWireSourceConfig};

/// Identifies a stream on a [`PipeWireConnection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct StreamId(u64);

/// A request to the PipeWire thread.
enum Command {
    OpenCapture {
        config: PipeWireSourceConfig,
        frames: Sender<FrameMessage>,
        oldest: crossbeam_channel::Receiver<FrameMessage>,
        reply: Sender<Result<StreamId, PipeWireError>>,
    },
    OpenOutput {
        config: PipeWireSinkConfig,
        alive: Arc<AtomicBool>,
        reply: Sender<Result<StreamId, PipeWireError>>,
    },
    Publish {
        id: StreamId,
        frame: VideoFrame,
    },
    Close {
        id: StreamId,
        done: Sender<()>,
    },
    Quit,
}

/// One connection to a PipeWire daemon, served by one thread with one main
/// loop. Capture sources and virtual cameras are streams on this connection,
/// and the connection keeps a list of the cameras in the PipeWire graph.
///
/// Clones share the connection. The thread stops when the last clone and the
/// last stream are dropped.
#[derive(Clone)]
pub struct PipeWireConnection {
    inner: Arc<Inner>,
}

struct Inner {
    commands: pw::channel::Sender<Command>,
    cameras: Arc<CameraList>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Quit);
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
    }
}

impl PipeWireConnection {
    /// Connects to the PipeWire daemon named `remote_name`, or the default
    /// one, and returns once the list of cameras is complete.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the thread cannot start or the connection
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// println!("{} cameras", connection.cameras().len());
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn connect(remote_name: Option<&str>) -> Result<Self, PipeWireError> {
        let remote_name = remote_name.map(ToOwned::to_owned);
        let cameras = Arc::new(CameraList::default());
        let (commands, commands_rx) = pw::channel::channel::<Command>();
        let (ready_tx, ready_rx) = bounded::<Result<(), PipeWireError>>(1);

        let thread_cameras = Arc::clone(&cameras);
        let worker = thread::Builder::new()
            .name("dp2-pipewire".into())
            .spawn(move || {
                if let Err(err) = run(
                    remote_name.as_deref(),
                    &thread_cameras,
                    commands_rx,
                    &ready_tx,
                ) {
                    let _ = ready_tx.send(Err(err));
                }
            })
            .map_err(|e| PipeWireError::Stream(format!("failed to spawn PipeWire thread: {e}")))?;

        let inner = Arc::new(Inner {
            commands,
            cameras,
            worker: Mutex::new(Some(worker)),
        });
        ready_rx
            .recv()
            .map_err(|_| PipeWireError::WorkerDisconnected)??;
        Ok(Self { inner })
    }

    /// Opens a capture stream for `config`.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the stream cannot be created or the
    /// PipeWire thread has stopped.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _source = connection.open_capture(PipeWireSourceConfig::new(None))?;
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn open_capture(
        &self,
        config: PipeWireSourceConfig,
    ) -> Result<PipeWireVideoSource, PipeWireError> {
        let info = SourceInfo {
            name: config
                .target
                .clone()
                .unwrap_or_else(|| config.stream_name.clone()),
            description: config.target.clone().map_or_else(
                || "Default PipeWire Camera".into(),
                |t| format!("PipeWire source {t}"),
            ),
        };
        let (frames, frames_rx) = bounded(config.queue_capacity.max(1));
        let oldest = frames_rx.clone();
        let id = self.request(|reply| Command::OpenCapture {
            config,
            frames,
            oldest,
            reply,
        })??;
        Ok(PipeWireVideoSource::new(info, id, frames_rx, self.clone()))
    }

    /// Opens a virtual camera stream for `config`. The connection leaves the
    /// virtual camera out of [`Self::cameras`].
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the stream cannot be created or the
    /// PipeWire thread has stopped.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSinkConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let config = PipeWireSinkConfig::new("dp2-depth", "Depth Camera", Dimensions::new(640, 480)?);
    /// let _sink = connection.open_output(config)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open_output(
        &self,
        config: PipeWireSinkConfig,
    ) -> Result<PipeWireVideoSink, PipeWireError> {
        let info = SinkInfo {
            name: config.node_name.clone(),
            description: config.node_description.clone(),
        };
        let alive = Arc::new(AtomicBool::new(true));
        let thread_alive = Arc::clone(&alive);
        let id = self.request(|reply| Command::OpenOutput {
            config,
            alive: thread_alive,
            reply,
        })??;
        Ok(PipeWireVideoSink::new(info, id, alive, self.clone()))
    }

    /// Returns the cameras in the PipeWire graph, sorted by node name.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// for camera in connection.cameras() {
    ///     println!("{}: {}", camera.name, camera.description);
    /// }
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn cameras(&self) -> Vec<VideoDeviceDescriptor> {
        self.inner.cameras.cameras()
    }

    /// Returns a subscription that wakes when a camera appears or
    /// disappears.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// # async fn example() -> Result<(), dp2_pipewire::PipeWireError> {
    /// let connection = PipeWireConnection::connect(None)?;
    /// let mut changes = connection.subscribe();
    /// changes.changed().await;
    /// println!("{} cameras", connection.cameras().len());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn subscribe(&self) -> ChangeSubscription {
        self.inner.cameras.subscribe()
    }

    pub(super) fn publish(&self, id: StreamId, frame: VideoFrame) -> Result<(), PipeWireError> {
        self.inner
            .commands
            .send(Command::Publish { id, frame })
            .map_err(|_| PipeWireError::WorkerDisconnected)
    }

    /// Closes the stream `id` and returns once the PipeWire thread has
    /// destroyed it.
    pub(super) fn close(&self, id: StreamId) {
        if let Err(err) = self.request(|done| Command::Close { id, done }) {
            debug!(error = %err, "PipeWire thread stopped before closing a stream");
        }
    }

    /// Creates a reply channel, passes its sender to `command` to build the
    /// command, sends the command, and waits for the reply.
    fn request<T>(&self, command: impl FnOnce(Sender<T>) -> Command) -> Result<T, PipeWireError> {
        let (reply, reply_rx) = bounded(1);
        self.inner
            .commands
            .send(command(reply))
            .map_err(|_| PipeWireError::WorkerDisconnected)?;
        reply_rx
            .recv()
            .map_err(|_| PipeWireError::WorkerDisconnected)
    }
}

/// The streams on the PipeWire thread.
struct Streams {
    core: pw::core::CoreRc,
    cameras: Arc<CameraList>,
    next_id: u64,
    captures: HashMap<StreamId, Capture>,
    outputs: HashMap<StreamId, Output>,
}

impl Streams {
    fn next_id(&mut self) -> StreamId {
        self.next_id += 1;
        StreamId(self.next_id)
    }

    /// Tells every capture about a new link from `output` to `input`.
    fn link_added(&self, output: u32, input: u32) {
        for capture in self.captures.values() {
            capture.link_added(output, input);
        }
    }

    /// Tells every capture that the node `id` was removed.
    fn node_removed(&self, id: u32) {
        for capture in self.captures.values() {
            capture.node_removed(id);
        }
    }

    /// Handles `command` and returns whether the thread keeps running.
    fn handle(&mut self, command: Command) -> bool {
        match command {
            Command::OpenCapture {
                config,
                frames,
                oldest,
                reply,
            } => {
                let opened = capture::open(&self.core, &config, frames, oldest).map(|capture| {
                    let id = self.next_id();
                    self.captures.insert(id, capture);
                    id
                });
                let _ = reply.send(opened);
            }
            Command::OpenOutput {
                config,
                alive,
                reply,
            } => {
                self.cameras.exclude(&config.node_name);
                let opened = output::open(&self.core, &config, alive).map(|output| {
                    let id = self.next_id();
                    self.outputs.insert(id, output);
                    id
                });
                if opened.is_err() {
                    self.cameras.include(&config.node_name);
                }
                let _ = reply.send(opened);
            }
            Command::Publish { id, frame } => {
                if let Some(output) = self.outputs.get(&id) {
                    output.publish(frame);
                }
            }
            Command::Close { id, done } => {
                self.captures.remove(&id);
                if let Some(output) = self.outputs.remove(&id) {
                    self.cameras.include(output.node_name());
                }
                let _ = done.send(());
            }
            Command::Quit => {
                self.captures.clear();
                self.outputs.clear();
                return false;
            }
        }
        true
    }
}

fn run(
    remote_name: Option<&str>,
    cameras: &Arc<CameraList>,
    commands: pw::channel::Receiver<Command>,
    ready: &Sender<Result<(), PipeWireError>>,
) -> Result<(), PipeWireError> {
    pw::init();

    let mainloop =
        pw::main_loop::MainLoopRc::new(None).map_err(|e| PipeWireError::Connect(e.to_string()))?;
    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|e| PipeWireError::Connect(e.to_string()))?;
    let props = remote_name.map(|name| {
        let mut props = PropertiesBox::new();
        props.insert(*pw::keys::REMOTE_NAME, name);
        props
    });
    let core = context
        .connect_rc(props)
        .map_err(|e| PipeWireError::Connect(e.to_string()))?;
    let registry = core
        .get_registry_rc()
        .map_err(|e| PipeWireError::Connect(e.to_string()))?;

    let streams = Rc::new(RefCell::new(Streams {
        core: core.clone(),
        cameras: Arc::clone(cameras),
        next_id: 0,
        captures: HashMap::new(),
        outputs: HashMap::new(),
    }));

    let _registry_listener = registry
        .add_listener_local()
        .global({
            let cameras = Arc::clone(cameras);
            let streams = Rc::clone(&streams);
            move |global| {
                let Some(props) = global.props else {
                    return;
                };
                match global.type_ {
                    pw::types::ObjectType::Node => {
                        cameras.add_global(global.id, |key| props.get(key));
                    }
                    pw::types::ObjectType::Link => {
                        let node = |key| props.get(key).and_then(|id| id.parse::<u32>().ok());
                        if let (Some(output), Some(input)) = (
                            node(*pw::keys::LINK_OUTPUT_NODE),
                            node(*pw::keys::LINK_INPUT_NODE),
                        ) {
                            streams.borrow().link_added(output, input);
                        }
                    }
                    _ => {}
                }
            }
        })
        .global_remove({
            let cameras = Arc::clone(cameras);
            let streams = Rc::clone(&streams);
            move |id| {
                cameras.remove_global(id);
                streams.borrow().node_removed(id);
            }
        })
        .register();

    // The registry announces every existing global before the daemon answers
    // this sync, so the camera list is complete when the answer arrives.
    let initial_sync = core
        .sync(0)
        .map_err(|e| PipeWireError::Connect(e.to_string()))?;
    let ready = ready.clone();
    let _core_listener = core
        .add_listener_local()
        .done(move |id, seq| {
            if id == pw::core::PW_ID_CORE && seq == initial_sync {
                let _ = ready.send(Ok(()));
            }
        })
        .error(|id, seq, res, message| {
            warn!(id, seq, res, message, "PipeWire reported an error");
        })
        .register();

    let running = Rc::new(Cell::new(true));
    let _commands = commands.attach(mainloop.loop_(), {
        let streams = Rc::clone(&streams);
        let running = Rc::clone(&running);
        move |command| {
            if !streams.borrow_mut().handle(command) {
                running.set(false);
            }
        }
    });

    while running.get() {
        mainloop.loop_().iterate(Timeout::Infinite);
    }
    Ok(())
}
