// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::{Cell, RefCell},
    os::fd::BorrowedFd,
    rc::Rc,
    sync::Arc,
};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError, bounded, never, select};
use dp2_core::{
    CapturedFrame, Dimensions, DmaBufPlane, FrameImporter, FrameRate, SourceError, SourceInfo,
    SourceStop, VideoFrame, VideoSource,
};
use pipewire as pw;
use pw::{
    properties::PropertiesBox,
    spa,
    stream::{StreamListener, StreamRc, StreamState},
};
use spa::{
    buffer::DataType,
    param::{
        ParamType,
        format::{MediaSubtype, MediaType},
        format_utils::parse_format,
        video::VideoInfoRaw,
    },
    pod::Pod,
    utils::Direction,
};
use tracing::{debug, info, warn};

use super::{
    connection::{PipeWireConnection, StreamId},
    pods::{build_capture_buffers_pod, build_capture_format_pod},
};
use crate::{PipeWireError, PipeWireSourceConfig, SpaVideoFormat};

/// A captured frame, or the error that ended the capture stream.
type FrameMessage = Result<VideoFrame, PipeWireError>;

/// The PipeWire thread's end of a capture's channels.
pub(super) struct CaptureSender {
    queue: FrameQueue,
    rates: Latest<Option<FrameRate>>,
}

/// The handle's end of a capture's channels.
pub(super) struct CaptureReceiver {
    frames: Receiver<FrameMessage>,
    rates: Receiver<Option<FrameRate>>,
}

/// Creates the channels of a capture whose frame queue keeps `capacity`
/// frames.
pub(super) fn channels(capacity: usize) -> (CaptureSender, CaptureReceiver) {
    let (frames, frames_rx) = bounded(capacity.max(1));
    let (rates, rates_rx) = bounded(1);
    let sender = CaptureSender {
        queue: FrameQueue {
            frames,
            oldest: frames_rx.clone(),
        },
        rates: Latest {
            sender: rates,
            oldest: rates_rx.clone(),
        },
    };
    let receiver = CaptureReceiver {
        frames: frames_rx,
        rates: rates_rx,
    };
    (sender, receiver)
}

/// PipeWire video capture adapter implementing [`VideoSource`].
///
/// Create one with [`PipeWireConnection::open_capture`]. Dropping it closes the
/// capture stream.
pub struct PipeWireVideoSource {
    info: SourceInfo,
    id: StreamId,
    frames: Receiver<FrameMessage>,
    /// Receives the frame rate when PipeWire negotiates a format. Each format
    /// arrives before the frames that use it.
    rates: Receiver<Option<FrameRate>>,
    frame_rate: Option<FrameRate>,
    stop: SourceStop,
    /// Receives a message when `stop` is requested, which wakes a wait for
    /// frames.
    stop_requested: Receiver<()>,
    connection: PipeWireConnection,
}

impl PipeWireVideoSource {
    pub(super) fn new(
        info: SourceInfo,
        id: StreamId,
        channels: CaptureReceiver,
        connection: PipeWireConnection,
    ) -> Self {
        Self {
            info,
            id,
            frames: channels.frames,
            rates: channels.rates,
            frame_rate: None,
            stop: SourceStop::new(),
            stop_requested: never(),
            connection,
        }
    }

    /// Records the newest negotiated frame rate and returns `frame`.
    fn received(&mut self, frame: VideoFrame) -> VideoFrame {
        while let Ok(rate) = self.rates.try_recv() {
            self.frame_rate = rate;
        }
        frame
    }

    /// Makes [`VideoSource::next_frame`] return `Ok(None)` once `stop` is
    /// requested, including while it waits for a frame.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{SourceStop, SourceTarget};
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let stop = SourceStop::new();
    /// let _source = connection
    ///     .open_capture(PipeWireSourceConfig::new(SourceTarget::Default))?
    ///     .with_stop(stop.clone());
    /// stop.request();
    /// # Ok::<(), dp2_pipewire::PipeWireError>(())
    /// ```
    #[must_use]
    pub fn with_stop(mut self, stop: SourceStop) -> Self {
        let (wake, stop_requested) = bounded(1);
        stop.on_request(move || {
            let _ = wake.try_send(());
        });
        self.stop = stop;
        self.stop_requested = stop_requested;
        self
    }

    /// Attempts to receive the next frame within `timeout`, returning
    /// `Ok(None)` if no frame arrives before the deadline or the stream has
    /// ended.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] if frame decoding failed or the stream failed.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::time::Duration;
    ///
    /// use dp2_core::SourceTarget;
    /// use dp2_pipewire::{PipeWireConnection, PipeWireSourceConfig};
    ///
    /// let connection = PipeWireConnection::connect(None)?;
    /// let mut source = connection.open_capture(PipeWireSourceConfig::new(SourceTarget::Default))?;
    /// let _frame = source.recv_frame_timeout(Duration::from_secs(1))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn recv_frame_timeout(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<VideoFrame>, SourceError> {
        match self.frames.recv_timeout(timeout) {
            Ok(Ok(frame)) => Ok(Some(self.received(frame))),
            Ok(Err(err)) => Err(err.into()),
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => Ok(None),
        }
    }
}

impl VideoSource for PipeWireVideoSource {
    fn info(&self) -> SourceInfo {
        self.info.clone()
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        if self.stop.is_requested() {
            return Ok(None);
        }
        select! {
            recv(self.frames) -> message => match message {
                Ok(Ok(frame)) => Ok(Some(self.received(frame))),
                Ok(Err(err)) => Err(err.into()),
                Err(_) => Ok(None),
            },
            recv(self.stop_requested) -> _ => Ok(None),
        }
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.frame_rate
    }
}

impl Drop for PipeWireVideoSource {
    fn drop(&mut self) {
        self.connection.close(self.id);
    }
}

/// A channel that keeps only the newest value.
struct Latest<T> {
    sender: Sender<T>,
    oldest: Receiver<T>,
}

impl<T> Latest<T> {
    fn replace(&self, value: T) {
        let _ = self.oldest.try_recv();
        let _ = self.sender.try_send(value);
    }
}

/// The queue of captured frames. It keeps only the newest frames: when it is
/// full, the oldest frame is dropped to make room.
struct FrameQueue {
    frames: Sender<FrameMessage>,
    oldest: Receiver<FrameMessage>,
}

impl FrameQueue {
    fn push(&self, message: FrameMessage) {
        if let Err(TrySendError::Full(message)) = self.frames.try_send(message) {
            let _ = self.oldest.try_recv();
            let _ = self.frames.try_send(message);
        }
    }
}

/// The frame queue of a capture stream. It becomes `None` when the stream
/// ends, which disconnects the handle's receiver.
type SharedQueue = Rc<RefCell<Option<FrameQueue>>>;

/// Ends the capture and returns whether it was still running. The handle
/// receives `message`, if there is one, and then the end of the stream.
fn end(queue: &SharedQueue, message: Option<PipeWireError>) -> bool {
    let Some(ended) = queue.borrow_mut().take() else {
        return false;
    };
    if let Some(error) = message {
        ended.push(Err(error));
    }
    true
}

struct CaptureData {
    importer: Arc<dyn FrameImporter>,
    /// Whether the importer reads DMA-BUFs, so the stream asks for them.
    dma_buf: bool,
    format: Option<VideoInfoRaw>,
    sequence: u64,
    queue: SharedQueue,
    rates: Latest<Option<FrameRate>>,
}

/// A capture stream on the PipeWire thread.
pub(super) struct Capture {
    queue: SharedQueue,
    /// The node that feeds the stream, once PipeWire has linked one.
    source_node: Cell<Option<u32>>,
    _listener: StreamListener<CaptureData>,
    stream: StreamRc,
}

impl Capture {
    /// Records `output` as the capture's camera if the link from `output` to
    /// `input` ends at the capture's node.
    pub(super) fn link_added(&self, output: u32, input: u32) {
        if input == self.stream.node_id() {
            self.source_node.set(Some(output));
        }
    }

    /// Ends the capture if `node` was its camera.
    pub(super) fn node_removed(&self, node: u32) {
        if self.source_node.get() == Some(node)
            && end(&self.queue, Some(PipeWireError::CameraRemoved))
        {
            info!(
                node,
                "ended a capture stream because its camera was removed"
            );
        }
    }
}

/// Creates a capture stream for `config` that gives each buffer to
/// `importer` and delivers the frames and frame rates to `channels`.
pub(super) fn open(
    core: &pw::core::CoreRc,
    config: &PipeWireSourceConfig,
    importer: Arc<dyn FrameImporter>,
    channels: CaptureSender,
) -> Result<Capture, PipeWireError> {
    let mut props = PropertiesBox::new();
    props.insert(*pw::keys::MEDIA_TYPE, "Video");
    props.insert(*pw::keys::MEDIA_CATEGORY, "Capture");
    props.insert(*pw::keys::MEDIA_ROLE, "Camera");
    if let Some(target) = config.target.name() {
        props.insert(*pw::keys::TARGET_OBJECT, target.as_str());
    }

    let stream =
        StreamRc::new(core.clone(), &config.stream_name, props).map_err(PipeWireError::Stream)?;

    let queue = Rc::new(RefCell::new(Some(channels.queue)));
    let data = CaptureData {
        dma_buf: importer.accepts_dma_buf(),
        importer,
        format: None,
        sequence: 0,
        queue: Rc::clone(&queue),
        rates: channels.rates,
    };
    let listener = stream
        .add_local_listener_with_user_data(data)
        .state_changed(|_, data, old, new| handle_state_changed(data, &old, new))
        .param_changed(handle_param_changed)
        .process(handle_process)
        .register()
        .map_err(PipeWireError::Stream)?;

    let pod_bytes = build_capture_format_pod()?;
    let pod = Pod::from_bytes(&pod_bytes).ok_or(PipeWireError::InvalidPod)?;
    let mut params = [pod];

    let numeric_target = config
        .target
        .name()
        .and_then(|t| t.as_str().parse::<u32>().ok());
    stream
        .connect(
            Direction::Input,
            numeric_target,
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut params,
        )
        .map_err(PipeWireError::Stream)?;

    Ok(Capture {
        queue,
        source_node: Cell::new(None),
        _listener: listener,
        stream,
    })
}

/// Ends the frame queue when the stream fails or disconnects, so the handle
/// sees the end of the stream.
fn handle_state_changed(data: &mut CaptureData, old: &StreamState, new: StreamState) {
    debug!(?old, ?new, "PipeWire capture stream state changed");
    match new {
        StreamState::Error(message) => {
            warn!(error = %message, "PipeWire capture stream failed");
            end(&data.queue, Some(PipeWireError::StreamFailed(message)));
        }
        StreamState::Unconnected => {
            if end(&data.queue, None) {
                info!("PipeWire capture stream disconnected");
            }
        }
        StreamState::Connecting | StreamState::Paused | StreamState::Streaming => {}
    }
}

fn handle_param_changed(
    stream: &pw::stream::Stream,
    data: &mut CaptureData,
    id: u32,
    param: Option<&Pod>,
) {
    let Some(param) = param else {
        return;
    };
    if id != ParamType::Format.as_raw() {
        return;
    }
    let Ok((media_type, media_subtype)) = parse_format(param) else {
        return;
    };
    if media_type != MediaType::Video || media_subtype != MediaSubtype::Raw {
        return;
    }
    let mut format = VideoInfoRaw::default();
    if format.parse(param).is_err() {
        return;
    }
    let size = format.size();
    let framerate = format.framerate();
    let rate = FrameRate::new(framerate.num, framerate.denom);
    info!(
        width = size.width,
        height = size.height,
        format = ?format.format(),
        framerate = rate.map(FrameRate::per_second),
        "negotiated PipeWire capture video format"
    );
    data.rates.replace(rate);
    data.format = Some(format);

    match build_capture_buffers_pod(data.dma_buf) {
        Ok(bytes) => {
            if let Some(pod) = Pod::from_bytes(&bytes) {
                let mut params = [pod];
                if let Err(err) = stream.update_params(&mut params) {
                    warn!(error = %err, "could not send the capture buffer params");
                }
            }
        }
        Err(err) => warn!(error = %err, "could not build the capture buffer params"),
    }
}

fn handle_process(stream: &pw::stream::Stream, data: &mut CaptureData) {
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let queue = data.queue.borrow();
    let (Some(format), Some(queue)) = (&data.format, queue.as_ref()) else {
        return;
    };
    let video_size = format.size();
    let Ok(dimensions) = Dimensions::new(video_size.width, video_size.height) else {
        return;
    };
    let spa_format = match SpaVideoFormat::try_from(format.format()) {
        Ok(spa_format) => spa_format,
        Err(err) => {
            warn!(error = %err, "cannot decode the PipeWire capture format");
            return;
        }
    };
    let datas = buffer.datas_mut();
    let Some(plane) = datas.first_mut() else {
        return;
    };
    let chunk = plane.chunk();
    let offset = usize::try_from(chunk.offset()).unwrap_or(0);
    let size = usize::try_from(chunk.size()).unwrap_or(0);
    let stride = usize::try_from(chunk.stride()).unwrap_or(0);
    data.sequence += 1;
    let sequence = data.sequence;

    if data.dma_buf && plane.type_() == DataType::DmaBuf {
        let Some(fd) = borrow_fd(plane) else {
            return;
        };
        let start = usize::try_from(plane.as_raw().mapoffset)
            .unwrap_or(0)
            .saturating_add(offset);
        let captured = CapturedFrame::from_dma_buf(
            dimensions,
            spa_format.into(),
            DmaBufPlane::new(fd, start, size),
            stride,
            0,
            sequence,
        );
        queue.push(data.importer.import(&captured).map_err(PipeWireError::from));
        return;
    }

    let Some(slice) = plane.data() else {
        return;
    };
    let Some(valid) = slice.get(offset..offset.saturating_add(size)) else {
        return;
    };
    let captured = CapturedFrame::new(dimensions, spa_format.into(), valid, stride, 0, sequence);
    queue.push(data.importer.import(&captured).map_err(PipeWireError::from));
}

/// Borrows the DMA-BUF of `data`, which belongs to a dequeued buffer, or
/// returns `None` when the data has no file descriptor.
#[expect(
    unsafe_code,
    reason = "pipewire-rs returns a buffer's file descriptor as a RawFd, and only unsafe code can borrow one"
)]
fn borrow_fd(data: &spa::buffer::Data) -> Option<BorrowedFd<'_>> {
    let fd = data.fd();
    // SAFETY: PipeWire keeps the file descriptors of a dequeued buffer open
    // until the buffer is queued again, and the borrow cannot outlive
    // `data`, which borrows the dequeued buffer.
    (fd >= 0).then(|| unsafe { BorrowedFd::borrow_raw(fd) })
}
