// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    mem::{ManuallyDrop, forget},
    os::fd::BorrowedFd,
    rc::Rc,
    sync::Arc,
};

use crossbeam_channel::{Receiver, Sender, TrySendError, bounded, never, select};
use dp2_core::{
    CaptureFormat, CapturedFrame, DmaBufPlane, FrameImport, FrameImporter, FrameRate, ImportError,
    SourceError, SourceInfo, SourceStop, VideoFrame, VideoSource,
};
use pipewire as pw;
use pw::{
    buffer::Buffer,
    properties::PropertiesBox,
    spa,
    stream::{StreamListener, StreamRc, StreamState, StreamWeak},
};
use self_cell::self_cell;
use spa::{buffer::DataType, param::ParamType, pod::Pod, utils::Direction};
use tracing::{debug, info, warn};

use super::{
    connection::{ImportJob, PipeWireConnection, StreamId},
    pods::{
        CaptureVideo, VideoMode, build_capture_buffers_pod, build_capture_format_pods,
        parse_capture_format,
    },
};
use crate::{PipeWireError, PipeWireSourceConfig};

/// A captured frame, or the error that ended the capture stream.
type FrameMessage = Result<FrameImport, PipeWireError>;

/// The PipeWire thread's end of a capture's channels.
#[derive(Clone)]
pub(super) struct CaptureSender {
    queue: FrameQueue,
    formats: Latest<CaptureVideo>,
}

impl CaptureSender {
    pub(super) fn discard_frames(&self) {
        while self.queue.oldest.try_recv().is_ok() {}
    }
}

/// The handle's end of a capture's channels.
pub(super) struct CaptureReceiver {
    frames: Receiver<FrameMessage>,
    formats: Receiver<CaptureVideo>,
}

/// Creates the channels of a capture whose frame queue keeps `capacity`
/// frames.
pub(super) fn channels(capacity: usize) -> (CaptureSender, CaptureReceiver) {
    let (frames, frames_rx) = bounded(capacity.max(1));
    let (formats, formats_rx) = bounded(1);
    let sender = CaptureSender {
        queue: FrameQueue {
            frames,
            oldest: frames_rx.clone(),
        },
        formats: Latest {
            sender: formats,
            oldest: formats_rx.clone(),
        },
    };
    let receiver = CaptureReceiver {
        frames: frames_rx,
        formats: formats_rx,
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
    /// Receives each format that PipeWire negotiates, before the frames that
    /// use it.
    formats: Receiver<CaptureVideo>,
    format: Option<CaptureVideo>,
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
            formats: channels.formats,
            format: None,
            stop: SourceStop::new(),
            stop_requested: never(),
            connection,
        }
    }

    /// Records the newest negotiated format and returns `frame`.
    fn received(&mut self, frame: VideoFrame) -> VideoFrame {
        while let Ok(format) = self.formats.try_recv() {
            self.format = Some(format);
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
}

impl VideoSource for PipeWireVideoSource {
    fn info(&self) -> Option<SourceInfo> {
        Some(self.info.clone())
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
        if self.stop.is_requested() {
            return Ok(None);
        }
        select! {
            recv(self.frames) -> message => match message {
                Ok(Ok(import)) => {
                    let frame = import.finish().map_err(PipeWireError::from)?;
                    Ok(Some(self.received(frame)))
                }
                Ok(Err(err)) => Err(err.into()),
                Err(_) => Ok(None),
            },
            recv(self.stop_requested) -> _ => Ok(None),
        }
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.format.and_then(|format| format.rate)
    }

    fn capture_format(&self) -> Option<CaptureFormat> {
        self.format.map(|format| format.format)
    }
}

impl Drop for PipeWireVideoSource {
    fn drop(&mut self) {
        self.connection.close(self.id);
    }
}

/// A channel that keeps only the newest value.
#[derive(Clone)]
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
#[derive(Clone)]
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
    stream: StreamWeak,
    jobs: ImportSender,
    imports: Rc<RefCell<CaptureImports>>,
    /// Whether the importer reads DMA-BUFs, so the stream asks for them.
    dma_buf: bool,
    format: Option<CaptureVideo>,
    sequence: Rc<Cell<u64>>,
    queue: SharedQueue,
    formats: Latest<CaptureVideo>,
}

/// Imports can finish after PipeWire replaces the stream for a new mode.
/// Their sequence numbers and count follow the capture handle.
#[derive(Default)]
pub(super) struct CaptureProgress {
    sequence: Rc<Cell<u64>>,
    in_flight: usize,
}

/// A capture stream on the PipeWire thread.
pub(super) struct Capture {
    queue: SharedQueue,
    imports: Rc<RefCell<CaptureImports>>,
    /// The node that feeds the stream, once PipeWire has linked one.
    source_node: Cell<Option<u32>>,
    formats: Latest<CaptureVideo>,
    sequence: Rc<Cell<u64>>,
    _listener: StreamListener<CaptureData>,
    stream: StreamRc,
}

impl Capture {
    pub(super) fn progress(&self) -> CaptureProgress {
        CaptureProgress {
            sequence: Rc::clone(&self.sequence),
            in_flight: self.imports.borrow().in_flight,
        }
    }

    pub(super) fn channels(&self) -> Option<CaptureSender> {
        Some(CaptureSender {
            queue: self.queue.borrow().as_ref()?.clone(),
            formats: self.formats.clone(),
        })
    }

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
            self.imports.borrow_mut().invalidate();
            info!(
                node,
                "ended a capture stream because its camera was removed"
            );
        }
    }

    pub(super) fn complete_import(&self, sequence: u64, frame: Result<FrameImport, ImportError>) {
        let mut imports = self.imports.borrow_mut();
        imports.complete(sequence, frame);
        if let Some(queue) = self.queue.borrow().as_ref() {
            imports.deliver(queue);
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.imports.borrow_mut().invalidate();
    }
}

pub(super) struct ImportSender {
    id: StreamId,
    jobs: Sender<ImportJob>,
}

impl ImportSender {
    pub(super) const fn new(id: StreamId, jobs: Sender<ImportJob>) -> Self {
        Self { id, jobs }
    }

    fn start(&self, sequence: u64, import: FrameImport) -> bool {
        self.jobs
            .send(ImportJob {
                id: self.id,
                sequence,
                import,
            })
            .is_ok()
    }
}

type Dequeued<'s> = Option<ManuallyDrop<Buffer<'s>>>;

self_cell!(
    struct CaptureBuffer {
        owner: StreamRc,

        #[covariant]
        dependent: Dequeued,
    }
);

impl CaptureBuffer {
    fn requeue(&mut self) {
        self.with_dependent_mut(|_, buffer| drop(buffer.take().map(ManuallyDrop::into_inner)));
    }

    fn forget(&mut self) {
        self.with_dependent_mut(|_, buffer| {
            if let Some(buffer) = buffer.take() {
                forget(ManuallyDrop::into_inner(buffer));
            }
        });
    }
}

struct OrderedImport {
    sequence: u64,
    buffer: CaptureBuffer,
    state: ImportState,
}

enum ImportState {
    Pending,
    Ready(FrameMessage),
    Discarded,
}

#[derive(Default)]
struct CaptureImports {
    frames: VecDeque<OrderedImport>,
    buffer_count: usize,
    in_flight: usize,
}

impl CaptureImports {
    fn with_pending(in_flight: usize) -> Self {
        Self {
            in_flight,
            ..Self::default()
        }
    }

    fn can_submit(&self) -> bool {
        // A replacement pool can reuse the previous pool's DMA-BUFs.
        self.frames.len() < self.buffer_count && (self.in_flight == 0 || !self.frames.is_empty())
    }

    fn complete(&mut self, sequence: u64, frame: Result<FrameImport, ImportError>) {
        self.in_flight -= 1;
        if let Some(next) = self.frames.front_mut()
            && next.sequence == sequence
        {
            next.state = match frame {
                Err(ImportError::Device(err)) => {
                    debug!(error = %err, sequence, "discarded a capture after a device import failed");
                    ImportState::Discarded
                }
                frame => ImportState::Ready(frame.map_err(PipeWireError::from)),
            };
        }
    }

    fn deliver(&mut self, queue: &FrameQueue) {
        while let Some(mut next) = self
            .frames
            .pop_front_if(|next| !matches!(next.state, ImportState::Pending))
        {
            next.buffer.requeue();
            if let ImportState::Ready(frame) = next.state {
                queue.push(frame);
            }
        }
    }

    fn invalidate(&mut self) {
        // PipeWire clears the entire pool on the first removal. A later
        // completion must never requeue a buffer from that pool.
        self.buffer_count = 0;
        for mut frame in self.frames.drain(..) {
            frame.buffer.forget();
        }
    }
}

/// Creates a capture stream for `config` that gives each buffer to
/// `importer` and delivers the frames and negotiated formats to `channels`.
pub(super) fn open(
    core: &pw::core::CoreRc,
    config: &PipeWireSourceConfig,
    importer: Arc<dyn FrameImporter>,
    channels: CaptureSender,
    jobs: ImportSender,
    mode: Option<VideoMode>,
    progress: CaptureProgress,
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
    let imports = Rc::new(RefCell::new(CaptureImports::with_pending(
        progress.in_flight,
    )));
    let data = CaptureData {
        dma_buf: importer.accepts_dma_buf(),
        importer,
        stream: stream.downgrade(),
        jobs,
        imports: Rc::clone(&imports),
        format: None,
        sequence: Rc::clone(&progress.sequence),
        queue: Rc::clone(&queue),
        formats: channels.formats.clone(),
    };
    let listener = stream
        .add_local_listener_with_user_data(data)
        .state_changed(|_, data, old, new| handle_state_changed(data, &old, new))
        .param_changed(handle_param_changed)
        .add_buffer(|_, data, _| data.imports.borrow_mut().buffer_count += 1)
        .remove_buffer(|_, data, _| data.imports.borrow_mut().invalidate())
        .process(|_, data| handle_process(data))
        .register()
        .map_err(PipeWireError::Stream)?;

    let mut pod_bytes = build_capture_format_pods(mode)?;
    if mode.is_some() {
        pod_bytes.extend(build_capture_format_pods(None)?);
    }
    let mut params = pod_bytes
        .iter()
        .map(|bytes| Pod::from_bytes(bytes).ok_or(PipeWireError::InvalidPod))
        .collect::<Result<Vec<_>, _>>()?;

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
        imports,
        source_node: Cell::new(None),
        formats: channels.formats,
        sequence: progress.sequence,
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
            data.imports.borrow_mut().invalidate();
        }
        StreamState::Unconnected => {
            if end(&data.queue, None) {
                info!("PipeWire capture stream disconnected");
            }
            data.imports.borrow_mut().invalidate();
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
    if id != ParamType::Format.as_raw() {
        return;
    }
    data.imports.borrow_mut().invalidate();
    data.format = None;
    let Some(param) = param else {
        return;
    };
    let Some(format) = parse_capture_format(param.as_bytes()) else {
        warn!("PipeWire negotiated a capture format that dp2 did not offer");
        return;
    };
    info!(
        width = format.dimensions.width(),
        height = format.dimensions.height(),
        format = %format.format,
        framerate = format.rate.map(FrameRate::per_second),
        "negotiated PipeWire capture video format"
    );
    data.formats.replace(format);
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

fn handle_process(data: &mut CaptureData) {
    let Some(stream) = data.stream.upgrade() else {
        return;
    };
    let mut buffer = CaptureBuffer::new(stream, |owner| {
        owner.dequeue_buffer().map(ManuallyDrop::new)
    });
    let mut imports = data.imports.borrow_mut();
    let queue = data.queue.borrow();
    let (Some(format), Some(queue)) = (data.format, queue.as_ref()) else {
        buffer.requeue();
        return;
    };
    if !imports.can_submit() {
        buffer.requeue();
        return;
    }
    let sequence = data.sequence.get() + 1;
    let import = buffer.with_dependent_mut(|_, buffer| {
        prepare_import(buffer.as_deref_mut()?, format, data, sequence)
    });
    let Some(import) = import else {
        buffer.requeue();
        return;
    };
    data.sequence.set(sequence);

    let state = match import {
        Ok(import @ FrameImport::Pending(_)) => {
            if !data.jobs.start(sequence, import) {
                buffer.forget();
                return;
            }
            imports.in_flight += 1;
            ImportState::Pending
        }
        frame if imports.frames.is_empty() => {
            buffer.requeue();
            queue.push(frame);
            return;
        }
        frame => ImportState::Ready(frame),
    };
    imports.frames.push_back(OrderedImport {
        sequence,
        buffer,
        state,
    });
}

fn prepare_import(
    buffer: &mut Buffer<'_>,
    format: CaptureVideo,
    data: &CaptureData,
    sequence: u64,
) -> Option<FrameMessage> {
    let CaptureVideo {
        format: capture_format,
        dimensions,
        yuv_matrix,
        yuv_range,
        ..
    } = format;
    let datas = buffer.datas_mut();
    let plane = datas.first_mut()?;
    let chunk = plane.chunk();
    let offset = usize::try_from(chunk.offset()).unwrap_or(0);
    let size = usize::try_from(chunk.size()).unwrap_or(0);
    let stride = usize::try_from(chunk.stride()).unwrap_or(0);
    let captured = if data.dma_buf && plane.type_() == DataType::DmaBuf {
        let fd = borrow_fd(plane)?;
        let start = usize::try_from(plane.as_raw().mapoffset)
            .unwrap_or(0)
            .saturating_add(offset);
        CapturedFrame::from_dma_buf(
            dimensions,
            capture_format,
            DmaBufPlane::new(fd, start, size),
            stride,
            0,
            sequence,
        )
    } else {
        let slice = plane.data()?;
        let valid = slice.get(offset..offset.saturating_add(size))?;
        CapturedFrame::new(dimensions, capture_format, valid, stride, 0, sequence)
    }
    .with_yuv_matrix(yuv_matrix)
    .with_yuv_range(yuv_range);
    Some(
        Arc::clone(&data.importer)
            .prepare_import(&captured)
            .map_err(PipeWireError::from),
    )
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

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn a_reopened_stream_waits_for_the_old_streams_last_import() {
        let mut imports = CaptureImports::with_pending(1);
        imports.buffer_count = 3;

        let while_pending = imports.can_submit();
        imports.complete(9, Err(ImportError::NotMapped));

        assert_eq!(
            (while_pending, imports.can_submit(), imports.frames.len()),
            (false, true, 0)
        );
    }
}
