// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
};

use crossbeam_channel::{Sender, bounded, unbounded};
use dp2_core::{
    CameraDemand, ChangeSubscription, CpuImporter, Dimensions, FrameImport, FrameImporter,
    ImportError, OutputMemoryAllocator, PreviewOutput, PreviewOutputFactory, PreviewStage,
    SinkError, SinkInfo, SourceInfo, SourceKind, SourceName, SourceTarget, VideoDeviceDescriptor,
    VideoFrame,
};
use pipewire as pw;
use pw::{loop_::Timeout, properties::PropertiesBox};
use tracing::{debug, info, warn};

use super::{
    PipeWireVideoSink, PipeWireVideoSource,
    capture::{self, Capture, CaptureProgress, CaptureSender},
    output::{self, Output, OutputRole, OutputSignals},
    pods::{CameraModeOffer, VideoMode},
    sources::SourceList,
};
use crate::{
    PipeWireError, PipeWireSinkConfig, PipeWireSourceConfig, Playback, PlaybackEvent, RateOffer,
    VideoPlayer,
};

/// Identifies a stream on a [`PipeWireConnection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct StreamId(u64);

/// Identifies a published video, so its player's frames reach its stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VideoId(u64);

pub(super) struct ImportJob {
    pub(super) id: StreamId,
    pub(super) sequence: u64,
    pub(super) import: FrameImport,
}

type OutputReply = Sender<Result<(StreamId, Option<u64>), PipeWireError>>;

/// A request to the PipeWire thread.
enum Command {
    SelectCameraSource(Option<SourceName>),
    OpenCapture {
        config: PipeWireSourceConfig,
        channels: CaptureSender,
        reply: Sender<Result<StreamId, PipeWireError>>,
    },
    OpenOutput {
        config: PipeWireSinkConfig,
        role: OutputRole,
        signals: OutputSignals,
        reply: OutputReply,
    },
    Publish {
        id: StreamId,
        frame: VideoFrame,
    },
    ForgetFrame {
        id: StreamId,
    },
    PublishVideo {
        id: VideoId,
        name: SourceName,
        config: PipeWireSinkConfig,
        path: PathBuf,
        playback: Playback,
        reply: Sender<Result<VideoDeviceDescriptor, PipeWireError>>,
    },
    VideoEvent {
        id: VideoId,
        event: PlaybackEvent,
    },
    RemoveVideo {
        name: SourceName,
        reply: Sender<Result<(), PipeWireError>>,
    },
    Close {
        id: StreamId,
        done: Sender<()>,
    },
    ImportReady {
        id: StreamId,
        sequence: u64,
        frame: Result<FrameImport, ImportError>,
    },
    /// A device write into one of an output's buffers has finished.
    OutputReady {
        id: StreamId,
    },
    Quit,
}

/// One connection to a PipeWire daemon, served by one thread with one main
/// loop. Capture sources, virtual cameras and looping videos are streams on
/// this connection, and the connection keeps a list of the cameras in the
/// PipeWire graph.
///
/// Clones share the connection. The thread stops when the last clone and the
/// last stream are dropped.
#[derive(Clone)]
pub struct PipeWireConnection {
    inner: Arc<Inner>,
}

struct Inner {
    commands: pw::channel::Sender<Command>,
    next_video: AtomicU64,
    sources: Arc<SourceList>,
    worker: Mutex<Option<JoinHandle<()>>>,
    import_waiter: Option<JoinHandle<()>>,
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
        if let Some(waiter) = self.import_waiter.take() {
            let _ = waiter.join();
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
        Self::connect_with(remote_name, Arc::new(CpuImporter))
    }

    /// Connects like [`PipeWireConnection::connect`], with captures that
    /// give each camera buffer to `importer`.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the thread cannot start or the connection
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::CpuImporter;
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let _connection = PipeWireConnection::connect_with(None, Arc::new(CpuImporter))?;
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn connect_with(
        remote_name: Option<&str>,
        importer: Arc<dyn FrameImporter>,
    ) -> Result<Self, PipeWireError> {
        Self::connect_with_outputs(remote_name, importer, None)
    }

    /// Connects like [`PipeWireConnection::connect_with`], with virtual
    /// cameras that allocate their buffers through `allocator`, so a device
    /// can write frames into the memory that a consumer maps.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the thread cannot start or the connection
    /// fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use dp2_core::CpuImporter;
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let _connection = PipeWireConnection::connect_with_outputs(None, Arc::new(CpuImporter), None)?;
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn connect_with_outputs(
        remote_name: Option<&str>,
        importer: Arc<dyn FrameImporter>,
        allocator: Option<Arc<dyn OutputMemoryAllocator>>,
    ) -> Result<Self, PipeWireError> {
        let remote_name = remote_name.map(ToOwned::to_owned);
        let sources = Arc::new(SourceList::default());
        let (commands, commands_rx) = pw::channel::channel::<Command>();
        let thread_commands = commands.clone();
        let (ready_tx, ready_rx) = bounded::<Result<(), PipeWireError>>(1);
        let (import_jobs, imports) = unbounded();
        let import_commands = commands.clone();
        let import_waiter = thread::Builder::new()
            .name("dp2-capture-wait".into())
            .spawn(move || {
                for ImportJob {
                    id,
                    sequence,
                    import,
                } in imports
                {
                    let frame = import.wait_for_device();
                    let _ = import_commands.send(Command::ImportReady {
                        id,
                        sequence,
                        frame,
                    });
                }
            })
            .map_err(PipeWireError::ThreadSpawn)?;

        let thread_sources = Arc::clone(&sources);
        let worker = thread::Builder::new()
            .name("dp2-pipewire".into())
            .spawn(move || {
                if let Err(err) = run(
                    remote_name.as_deref(),
                    (importer, allocator),
                    &thread_sources,
                    (thread_commands, commands_rx),
                    import_jobs,
                    &ready_tx,
                ) {
                    let _ = ready_tx.send(Err(err));
                }
            })
            .map_err(PipeWireError::ThreadSpawn)?;

        let inner = Arc::new(Inner {
            commands,
            next_video: AtomicU64::new(0),
            sources,
            worker: Mutex::new(Some(worker)),
            import_waiter: Some(import_waiter),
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
    /// use dp2_core::SourceTarget;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let _source = connection.open_capture(PipeWireSourceConfig::new(SourceTarget::Default))?;
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    pub fn open_capture(
        &self,
        config: PipeWireSourceConfig,
    ) -> Result<PipeWireVideoSource, PipeWireError> {
        let info = match &config.target {
            SourceTarget::Default => SourceInfo {
                name: SourceName::new(config.stream_name.clone())?,
                description: "Default PipeWire Camera".into(),
            },
            SourceTarget::Named(name) => SourceInfo {
                name: name.clone(),
                description: format!("PipeWire source {name}"),
            },
        };
        let (channels, receiver) = capture::channels(config.queue_capacity);
        let id = self.request(|reply| Command::OpenCapture {
            config,
            channels,
            reply,
        })??;
        Ok(PipeWireVideoSource::new(info, id, receiver, self.clone()))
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
        self.open_video_output(config, OutputRole::Camera, None)
            .map(|(sink, _)| sink)
    }

    /// Publishes a virtual camera as [`PipeWireConnection::open_output`]
    /// does, and records in `demand` whether a consumer reads it. `demand`
    /// reports no reader once the camera is closed.
    ///
    /// # Errors
    ///
    /// Returns a [`PipeWireError`] if the stream cannot be created or
    /// connected.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{CameraDemand, Dimensions};
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSinkConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let config = PipeWireSinkConfig::new("dp2-depth", "Depth Camera", Dimensions::new(640, 480)?);
    /// let demand = CameraDemand::default();
    /// let _sink = connection.open_output_with_demand(config, demand.clone())?;
    /// assert!(!demand.is_reading());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn open_output_with_demand(
        &self,
        config: PipeWireSinkConfig,
        demand: CameraDemand,
    ) -> Result<PipeWireVideoSink, PipeWireError> {
        self.open_video_output(config, OutputRole::Camera, Some(demand))
            .map(|(sink, _)| sink)
    }

    /// Sets the source whose modes the virtual camera advertises.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::SourceName;
    /// use dp2_pipewire::PipeWireConnection;
    /// let connection = PipeWireConnection::connect(None)?;
    /// connection.set_camera_source(Some(SourceName::new("my-camera")?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_camera_source(&self, source: Option<SourceName>) {
        let _ = self
            .inner
            .commands
            .send(Command::SelectCameraSource(source));
    }

    fn open_video_output(
        &self,
        config: PipeWireSinkConfig,
        role: OutputRole,
        demand: Option<CameraDemand>,
    ) -> Result<(PipeWireVideoSink, Option<u64>), PipeWireError> {
        let info = SinkInfo {
            name: config.node_name.clone(),
            description: config.node_description.clone(),
        };
        let alive = Arc::new(AtomicBool::new(true));
        let thread_alive = Arc::clone(&alive);
        let (id, serial) = self.request(|reply| Command::OpenOutput {
            config,
            role,
            signals: OutputSignals {
                alive: thread_alive,
                demand,
            },
            reply,
        })??;
        Ok((
            PipeWireVideoSink::new(info, id, alive, self.clone()),
            serial,
        ))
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
        self.inner.sources.cameras()
    }

    /// Plays `path` in a loop with `player` and publishes it as a camera
    /// node, named after `config`, at the video's own frame rate, and returns
    /// its description. If another published video has that node name, the
    /// node name gets a numeric suffix. The video stays until
    /// [`Self::remove_video`] removes it, its stream ends, or its playback
    /// stops.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError`] if the video cannot be played, the stream
    /// cannot be created, or the PipeWire thread has stopped.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_core::Dimensions;
    /// use dp2_pipewire::{GstVideoPlayer, PipeWireConnection, PipeWireSinkConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let config = PipeWireSinkConfig::new("dp2-video-clip", "clip.webm", Dimensions::new(640, 480)?);
    /// let published = connection.publish_video(config, Path::new("clip.webm"), &GstVideoPlayer)?;
    /// println!("published {}", published.name);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn publish_video(
        &self,
        mut config: PipeWireSinkConfig,
        path: &Path,
        player: &dyn VideoPlayer,
    ) -> Result<VideoDeviceDescriptor, PipeWireError> {
        let name = config.node_name.parse()?;
        let id = VideoId(self.inner.next_video.fetch_add(1, Ordering::Relaxed));
        let commands = self.inner.commands.clone();
        let playback = player.play(
            path,
            config.dimensions,
            Box::new(move |event| {
                let _ = commands.send(Command::VideoEvent { id, event });
            }),
        )?;
        config.framerate = playback.frame_rate();
        config.rate_offer = RateOffer::Exact;
        let path = path.to_path_buf();
        self.request(|reply| Command::PublishVideo {
            id,
            name,
            config,
            path,
            playback,
            reply,
        })?
    }

    /// Removes the published video `name`.
    ///
    /// # Errors
    ///
    /// Returns [`PipeWireError::UnknownVideo`] if no published video has that
    /// name, or [`PipeWireError::WorkerDisconnected`] if the PipeWire thread
    /// has stopped.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::SourceName;
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// connection.remove_video(&SourceName::new("dp2-video-clip")?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn remove_video(&self, name: &SourceName) -> Result<(), PipeWireError> {
        let name = name.clone();
        self.request(|reply| Command::RemoveVideo { name, reply })?
    }

    /// Returns the published videos, sorted by node name.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_pipewire::PipeWireConnection;
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// assert!(connection.videos().is_empty());
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn videos(&self) -> Vec<VideoDeviceDescriptor> {
        self.inner.sources.videos()
    }

    /// Returns a subscription that wakes when a camera or a published video
    /// appears or disappears.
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
        self.inner.sources.subscribe()
    }

    pub(super) fn publish(&self, id: StreamId, frame: VideoFrame) -> Result<(), PipeWireError> {
        self.inner
            .commands
            .send(Command::Publish { id, frame })
            .map_err(|_| PipeWireError::WorkerDisconnected)
    }

    /// Makes the output `id` forget its latest frame.
    pub(super) fn forget_frame(&self, id: StreamId) {
        if self
            .inner
            .commands
            .send(Command::ForgetFrame { id })
            .is_err()
        {
            debug!("PipeWire thread stopped before an output forgot its frame");
        }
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

/// A video that the connection publishes in a loop. Its player sends each
/// frame to the PipeWire thread when the frame is due.
struct Video {
    id: VideoId,
    output: Output,
    _playback: Playback,
}

enum Closing {
    Output(Output, Option<Sender<()>>),
    Video(Video),
    Playback(Playback),
}

impl Closing {
    fn finish(self) {
        match self {
            Self::Output(output, done) => {
                drop(output);
                if let Some(done) = done {
                    let _ = done.send(());
                }
            }
            Self::Video(video) => drop(video),
            Self::Playback(playback) => drop(playback),
        }
    }
}

impl PreviewOutputFactory for PipeWireConnection {
    fn open(
        &self,
        stage: PreviewStage,
        dimensions: Dimensions,
    ) -> Result<PreviewOutput, SinkError> {
        let (node, description) = match stage {
            PreviewStage::Input => ("dp2-preview-stream-input", "dp2 input preview"),
            PreviewStage::Output => ("dp2-preview-stream-output", "dp2 output preview"),
        };
        let config = PipeWireSinkConfig::new(node, description, dimensions);
        let (sink, serial) = self.open_video_output(config, OutputRole::Preview, None)?;
        let serial = serial.ok_or(PipeWireError::PreviewNodeUnavailable)?;
        Ok(PreviewOutput {
            serial,
            sink: Box::new(sink),
        })
    }
}

struct PreviewRegistration {
    id: StreamId,
    reply: OutputReply,
}

#[derive(Default)]
struct PendingModes {
    seq: Option<pw::spa::utils::result::AsyncSeq>,
    offers: Vec<CameraModeOffer>,
}

struct CameraFormats {
    name: SourceName,
    pending: Rc<RefCell<PendingModes>>,
    offers: Vec<CameraModeOffer>,
    _listener: pw::node::NodeListener,
    _node: Rc<pw::node::Node>,
}

impl CameraFormats {
    fn new(core: &pw::core::CoreRc, node: pw::node::Node, name: SourceName) -> Self {
        let node = Rc::new(node);
        let pending = Rc::new(RefCell::new(PendingModes::default()));
        let listener = node
            .add_listener_local()
            .info({
                let node = Rc::downgrade(&node);
                let core = core.clone();
                let pending = Rc::clone(&pending);
                move |info| {
                    if !info
                        .change_mask()
                        .contains(pw::node::NodeChangeMask::PARAMS)
                    {
                        return;
                    }
                    let Some(node) = node.upgrade() else {
                        return;
                    };
                    let mut pending = pending.borrow_mut();
                    pending.offers.clear();
                    node.enum_params(0, Some(pw::spa::param::ParamType::EnumFormat), 0, u32::MAX);
                    pending.seq = core.sync(0).ok();
                }
            })
            .param({
                let pending = Rc::clone(&pending);
                move |_, param_type, _, _, pod| {
                    if param_type == pw::spa::param::ParamType::EnumFormat
                        && let Some(offer) =
                            pod.and_then(|pod| CameraModeOffer::parse(pod.as_bytes()))
                    {
                        let mut pending = pending.borrow_mut();
                        if !pending.offers.contains(&offer) {
                            pending.offers.push(offer);
                        }
                    }
                }
            })
            .register();
        Self {
            name,
            pending,
            offers: Vec::new(),
            _listener: listener,
            _node: node,
        }
    }

    fn done(&mut self, seq: pw::spa::utils::result::AsyncSeq) {
        let mut pending = self.pending.borrow_mut();
        if pending.seq == Some(seq) {
            self.offers = std::mem::take(&mut pending.offers);
            pending.seq = None;
        }
    }
}

struct OpenedCapture {
    config: PipeWireSourceConfig,
    mode: Option<VideoMode>,
    stream: Capture,
}

/// The streams on the PipeWire thread.
struct Streams {
    core: pw::core::CoreRc,
    importer: Arc<dyn FrameImporter>,
    allocator: Option<Arc<dyn OutputMemoryAllocator>>,
    /// Sends commands to this thread, as an output's waiter does when a
    /// device write has finished.
    commands: pw::channel::Sender<Command>,
    import_jobs: Sender<ImportJob>,
    sources: Arc<SourceList>,
    camera_source: Option<SourceName>,
    camera_formats: HashMap<u32, CameraFormats>,
    next_id: u64,
    captures: HashMap<StreamId, OpenedCapture>,
    outputs: HashMap<StreamId, Output>,
    node_serials: HashMap<u32, u64>,
    pending_previews: Vec<PreviewRegistration>,
    videos: BTreeMap<SourceName, Video>,
    /// The command channel stays locked while it delivers a command. A
    /// playback thread or a GPU fence waiter can need that lock to exit.
    closing: Vec<Closing>,
}

impl Streams {
    fn camera_offers<'a>(
        formats: &'a HashMap<u32, CameraFormats>,
        source: Option<&SourceName>,
    ) -> &'a [CameraModeOffer] {
        formats
            .values()
            .find(|formats| Some(&formats.name) == source)
            .map_or(&[], |formats| &formats.offers)
    }

    fn update_camera_offers(&mut self) {
        let offers = Self::camera_offers(&self.camera_formats, self.camera_source.as_ref());
        for output in self.outputs.values_mut() {
            if output.role() == OutputRole::Camera {
                output.update_camera_offers(offers);
            }
        }
    }

    fn capture_mode(&self) -> Option<VideoMode> {
        self.camera_source.as_ref()?;
        self.outputs
            .values()
            .filter(|output| output.role() == OutputRole::Camera)
            .find_map(Output::active_mode)
            .or_else(|| {
                Self::camera_offers(&self.camera_formats, self.camera_source.as_ref())
                    .iter()
                    .find_map(CameraModeOffer::preferred)
            })
    }

    fn next_id(&mut self) -> StreamId {
        self.next_id += 1;
        StreamId(self.next_id)
    }

    /// Tells every capture about a new link from `output` to `input`.
    fn link_added(&self, output: u32, input: u32) {
        for capture in self.captures.values() {
            capture.stream.link_added(output, input);
        }
    }

    /// Tells every capture that the node `id` was removed.
    fn node_removed(&self, id: u32) {
        for capture in self.captures.values() {
            capture.stream.node_removed(id);
        }
    }

    /// Returns `base`, or `base` with the first numeric suffix that no
    /// published video uses.
    fn unique_video_name(&self, base: SourceName) -> SourceName {
        if !self.videos.contains_key(&base) {
            return base;
        }
        // There are fewer published videos than suffixes in this range, so one
        // of them is free.
        (2..=self.videos.len() + 2)
            .map(|index| format!("{base}-{index}"))
            .find(|candidate| !self.videos.contains_key(candidate.as_str()))
            .map_or(base, |name| {
                SourceName::new(name).expect("the generated name has a numeric suffix")
            })
    }

    fn publish_video(
        &mut self,
        id: VideoId,
        name: SourceName,
        mut config: PipeWireSinkConfig,
        path: &Path,
        playback: Playback,
    ) -> Result<VideoDeviceDescriptor, PipeWireError> {
        let name = self.unique_video_name(name);
        config.node_name = name.to_string();
        self.sources.exclude(&config.node_name);
        let output = match output::open(
            &self.core,
            &config,
            OutputRole::Camera,
            OutputSignals {
                alive: Arc::new(AtomicBool::new(true)),
                demand: None,
            },
            &[],
            None,
            Arc::new(|| {}),
        ) {
            Ok(output) => output,
            Err(err) => {
                self.sources.include(&config.node_name);
                self.closing.push(Closing::Playback(playback));
                return Err(err);
            }
        };
        let descriptor = VideoDeviceDescriptor {
            name: name.clone(),
            description: config.node_description,
            kind: SourceKind::ImportedVideo {
                path: path.to_path_buf(),
            },
        };
        self.videos.insert(
            name,
            Video {
                id,
                output,
                _playback: playback,
            },
        );
        self.sources.add_video(descriptor.clone());
        info!(node = %descriptor.name, path = %path.display(), "published a looping video");
        Ok(descriptor)
    }

    fn remove_video(&mut self, name: &SourceName) -> Result<(), PipeWireError> {
        let Some(video) = self.videos.remove(name) else {
            return Err(PipeWireError::UnknownVideo(name.clone()));
        };
        self.closing.push(Closing::Video(video));
        self.sources.include(name.as_str());
        self.sources.remove_video(name);
        Ok(())
    }

    /// Removes the published videos whose stream has failed or disconnected.
    fn remove_ended_videos(&mut self) {
        let ended: Vec<SourceName> = self
            .videos
            .iter()
            .filter(|(_, video)| video.output.has_ended())
            .map(|(name, _)| name.clone())
            .collect();
        for name in ended {
            warn!(node = %name, "removed a published video because its stream ended");
            let _ = self.remove_video(&name);
        }
    }

    /// Publishes the frame of video `id`, or removes the video when its
    /// playback ended.
    fn handle_video_event(&mut self, id: VideoId, event: PlaybackEvent) {
        let Some((name, video)) = self.videos.iter().find(|(_, video)| video.id == id) else {
            return;
        };
        match event {
            PlaybackEvent::Frame(frame) => video.output.publish(Rc::new(frame)),
            PlaybackEvent::Ended => {
                let name = name.clone();
                warn!(node = %name, "removed a published video because its playback stopped");
                let _ = self.remove_video(&name);
            }
        }
    }

    fn open_capture(
        &mut self,
        config: &PipeWireSourceConfig,
        channels: CaptureSender,
    ) -> Result<StreamId, PipeWireError> {
        let id = self.next_id();
        let mode = self
            .capture_mode()
            .filter(|_| config.target.name() == self.camera_source.as_ref());
        let stream = capture::open(
            &self.core,
            config,
            Arc::clone(&self.importer),
            channels,
            capture::ImportSender::new(id, self.import_jobs.clone()),
            mode,
            CaptureProgress::default(),
        )?;
        self.captures.insert(
            id,
            OpenedCapture {
                config: config.clone(),
                mode,
                stream,
            },
        );
        Ok(id)
    }

    fn update_capture_modes(&mut self) {
        let mode = self.capture_mode();
        for (id, capture) in &mut self.captures {
            let mode = mode.filter(|_| capture.config.target.name() == self.camera_source.as_ref());
            if capture.mode == mode {
                continue;
            }

            let Some(channels) = capture.stream.channels() else {
                continue;
            };

            let stream = capture::open(
                &self.core,
                &capture.config,
                Arc::clone(&self.importer),
                channels.clone(),
                capture::ImportSender::new(*id, self.import_jobs.clone()),
                mode,
                capture.stream.progress(),
            );
            capture.mode = mode;
            match stream {
                Ok(stream) => {
                    capture.stream = stream;
                    channels.discard_frames();
                }
                Err(error) => warn!(%error, "failed to reopen capture with the negotiated mode"),
            }
        }
    }

    fn open_output(
        &mut self,
        config: &PipeWireSinkConfig,
        role: OutputRole,
        signals: OutputSignals,
        reply: OutputReply,
    ) {
        let id = self.next_id();
        let commands = Mutex::new(self.commands.clone());
        let ready = Arc::new(move || {
            let commands = commands.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = commands.send(Command::OutputReady { id });
        });
        if role == OutputRole::Camera {
            self.sources.exclude(&config.node_name);
        }
        let offers = if config.mirror_source_modes {
            Self::camera_offers(&self.camera_formats, self.camera_source.as_ref())
        } else {
            &[]
        };
        let output = match output::open(
            &self.core,
            config,
            role,
            signals,
            offers,
            self.allocator.clone(),
            ready,
        ) {
            Ok(output) => output,
            Err(error) => {
                if role == OutputRole::Camera {
                    self.sources.include(&config.node_name);
                }
                let _ = reply.send(Err(error));
                return;
            }
        };
        self.outputs.insert(id, output);
        if role == OutputRole::Camera {
            let _ = reply.send(Ok((id, None)));
            return;
        }
        self.pending_previews
            .push(PreviewRegistration { id, reply });
    }

    fn register_previews(&mut self) {
        for pending in std::mem::take(&mut self.pending_previews) {
            let Some(output) = self.outputs.get(&pending.id) else {
                let _ = pending
                    .reply
                    .send(Err(PipeWireError::PreviewNodeUnavailable));
                continue;
            };
            let serial = self.node_serials.get(&output.node_id()).copied();
            if output.has_ended() {
                self.complete_preview(
                    pending.id,
                    &pending.reply,
                    Err(PipeWireError::PreviewNodeUnavailable),
                );
            } else if let Some(serial) = serial {
                self.complete_preview(pending.id, &pending.reply, Ok(serial));
            } else {
                self.pending_previews.push(pending);
            }
        }
    }

    fn fail_preview_registrations(&mut self) {
        for pending in std::mem::take(&mut self.pending_previews) {
            self.complete_preview(
                pending.id,
                &pending.reply,
                Err(PipeWireError::WorkerDisconnected),
            );
        }
    }

    fn complete_preview(
        &mut self,
        id: StreamId,
        reply: &OutputReply,
        serial: Result<u64, PipeWireError>,
    ) {
        let registered = serial.is_ok();
        if (reply.send(serial.map(|serial| (id, Some(serial)))).is_err() || !registered)
            && let Some(output) = self.outputs.remove(&id)
        {
            self.closing.push(Closing::Output(output, None));
        }
    }

    /// Handles `command` and returns whether the thread keeps running.
    fn handle(&mut self, command: Command) -> bool {
        match command {
            Command::SelectCameraSource(source) => self.camera_source = source,
            Command::OpenCapture {
                config,
                channels,
                reply,
            } => {
                let _ = reply.send(self.open_capture(&config, channels));
            }
            Command::OpenOutput {
                config,
                role,
                signals,
                reply,
            } => {
                self.open_output(&config, role, signals, reply);
            }
            Command::ForgetFrame { id } => {
                if let Some(output) = self.outputs.get(&id) {
                    output.forget_frame();
                }
            }
            Command::Publish { id, frame } => {
                if let Some(output) = self.outputs.get(&id) {
                    output.publish(Rc::new(frame));
                }
            }
            Command::PublishVideo {
                id,
                name,
                config,
                path,
                playback,
                reply,
            } => {
                let _ = reply.send(self.publish_video(id, name, config, &path, playback));
            }
            Command::VideoEvent { id, event } => self.handle_video_event(id, event),
            Command::RemoveVideo { name, reply } => {
                let _ = reply.send(self.remove_video(&name));
            }
            Command::Close { id, done } => {
                self.captures.remove(&id);
                if let Some(output) = self.outputs.remove(&id) {
                    if output.role() == OutputRole::Camera {
                        self.sources.include(output.node_name());
                    }
                    self.closing.push(Closing::Output(output, Some(done)));
                } else {
                    let _ = done.send(());
                }
            }
            Command::ImportReady {
                id,
                sequence,
                frame,
            } => {
                if let Some(capture) = self.captures.get(&id) {
                    capture.stream.complete_import(sequence, frame);
                }
            }
            Command::OutputReady { id } => {
                if let Some(output) = self.outputs.get(&id) {
                    output.complete_writes();
                }
            }
            Command::Quit => {
                self.captures.clear();
                self.closing.extend(
                    self.outputs
                        .drain()
                        .map(|(_, output)| Closing::Output(output, None)),
                );
                self.closing.extend(
                    std::mem::take(&mut self.videos)
                        .into_values()
                        .map(Closing::Video),
                );
                return false;
            }
        }
        true
    }
}

fn run(
    remote_name: Option<&str>,
    (importer, allocator): (
        Arc<dyn FrameImporter>,
        Option<Arc<dyn OutputMemoryAllocator>>,
    ),
    sources: &Arc<SourceList>,
    (sender, commands): (pw::channel::Sender<Command>, pw::channel::Receiver<Command>),
    import_jobs: Sender<ImportJob>,
    ready: &Sender<Result<(), PipeWireError>>,
) -> Result<(), PipeWireError> {
    pw::init();

    let mainloop = pw::main_loop::MainLoopRc::new(None).map_err(PipeWireError::Connect)?;
    let context = pw::context::ContextRc::new(&mainloop, None).map_err(PipeWireError::Connect)?;
    let props = remote_name.map(|name| {
        let mut props = PropertiesBox::new();
        props.insert(*pw::keys::REMOTE_NAME, name);
        props
    });
    let core = context.connect_rc(props).map_err(PipeWireError::Connect)?;
    let registry = core.get_registry_rc().map_err(PipeWireError::Connect)?;

    let streams = Rc::new(RefCell::new(Streams {
        core: core.clone(),
        importer,
        allocator,
        commands: sender,
        import_jobs,
        sources: Arc::clone(sources),
        camera_source: None,
        camera_formats: HashMap::new(),
        next_id: 0,
        captures: HashMap::new(),
        outputs: HashMap::new(),
        node_serials: HashMap::new(),
        pending_previews: Vec::new(),
        videos: BTreeMap::new(),
        closing: Vec::new(),
    }));

    let _registry_listener = follow_registry(&registry, sources, &streams);

    // The registry announces every existing global before the daemon answers
    // this sync, so the camera list is complete when the answer arrives.
    let initial_sync = core.sync(0).map_err(PipeWireError::Connect)?;
    let ready = ready.clone();
    let _core_listener = core
        .add_listener_local()
        .done({
            let streams = Rc::clone(&streams);
            move |id, seq| {
                if id != pw::core::PW_ID_CORE {
                    return;
                }
                if seq == initial_sync {
                    let _ = ready.send(Ok(()));
                }
                for formats in streams.borrow_mut().camera_formats.values_mut() {
                    formats.done(seq);
                }
            }
        })
        .error({
            let streams = Rc::clone(&streams);
            move |id, seq, res, message| {
                warn!(id, seq, res, message, "PipeWire reported an error");
                if id == pw::core::PW_ID_CORE {
                    streams.borrow_mut().fail_preview_registrations();
                }
            }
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

    drive(&mainloop, &streams, &running);
    Ok(())
}

/// Keeps the camera list current and tells captures about links into them and
/// about removed nodes.
fn follow_registry(
    registry: &pw::registry::RegistryRc,
    sources: &Arc<SourceList>,
    streams: &Rc<RefCell<Streams>>,
) -> pw::registry::Listener {
    registry
        .add_listener_local()
        .global({
            let sources = Arc::clone(sources);
            let streams = Rc::clone(streams);
            let registry = registry.downgrade();
            move |global| {
                let Some(props) = global.props else {
                    return;
                };
                match global.type_ {
                    pw::types::ObjectType::Node => {
                        let mut streams = streams.borrow_mut();
                        if let Some(name) = sources.add_global(global.id, |key| props.get(key))
                            && let Some(registry) = registry.upgrade()
                            && let Ok(node) = registry.bind::<pw::node::Node, _>(global)
                        {
                            let formats = CameraFormats::new(&streams.core, node, name);
                            streams.camera_formats.insert(global.id, formats);
                        }
                        if let Some(serial) = props
                            .get(*pw::keys::OBJECT_SERIAL)
                            .and_then(|serial| serial.parse().ok())
                        {
                            streams.node_serials.insert(global.id, serial);
                        }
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
            let sources = Arc::clone(sources);
            let streams = Rc::clone(streams);
            move |id| {
                sources.remove_global(id);
                let mut streams = streams.borrow_mut();
                streams.node_serials.remove(&id);
                streams.camera_formats.remove(&id);
                streams.node_removed(id);
            }
        })
        .register()
}

/// Closes streams and stops playback outside the command handler.
fn drive(
    mainloop: &pw::main_loop::MainLoopRc,
    streams: &Rc<RefCell<Streams>>,
    running: &Cell<bool>,
) {
    while running.get() {
        mainloop.loop_().iterate(Timeout::Infinite);
        let closing = {
            let mut streams = streams.borrow_mut();
            streams.update_camera_offers();
            streams.update_capture_modes();
            streams.register_previews();
            streams.remove_ended_videos();
            std::mem::take(&mut streams.closing)
        };
        for close in closing {
            close.finish();
        }
    }
}
