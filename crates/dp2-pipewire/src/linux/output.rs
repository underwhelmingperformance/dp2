// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::RefCell,
    os::fd::AsRawFd,
    rc::Rc,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use crossbeam_channel::Sender;
use dp2_core::{
    CameraDemand, Dimensions, FrameRate, OutputKind, OutputMemory, OutputMemoryAllocator,
    PendingWrite, PixelFormat, SinkError, SinkInfo, VideoFrame, VideoSink,
};
use pipewire as pw;
use pw::{
    properties::PropertiesBox,
    spa,
    stream::{StreamListener, StreamRc, StreamState},
};
use spa::{
    param::{
        ParamType,
        format::{MediaSubtype, MediaType},
        format_utils::parse_format,
        video::{VideoFlags, VideoInfoRaw},
    },
    pod::Pod,
    utils::Direction,
};
use tracing::{debug, info, warn};

use super::{
    connection::{PipeWireConnection, StreamId},
    pods::{
        CameraModeOffer, OutputBufferTypes, OutputFormat, VideoMode, build_buffers_pod,
        build_sink_format_pod,
    },
};
use crate::{
    EncodedBuffer, PipeWireError, PipeWireSinkConfig, SpaVideoFormat,
    format::{Scaling, encode_spa_frame_with_layout},
    output_buffers::{Completion, Fence, FenceStatus, OutputBuffers, STALL},
};

struct WriteFence(Arc<OnceLock<FenceStatus>>);

impl Fence for WriteFence {
    fn status(&self) -> FenceStatus {
        self.0.get().copied().unwrap_or(FenceStatus::Pending)
    }
}

struct DeviceWrite {
    write: Box<dyn PendingWrite>,
    memory: Arc<dyn OutputMemory>,
    fence: WriteFence,
}

impl DeviceWrite {
    fn finish(self) {
        let mut late = false;
        let status = loop {
            match self.write.wait(STALL) {
                Ok(true) => break FenceStatus::Signalled,
                Ok(false) if late => {}
                Ok(false) => {
                    warn!("a GPU write into an output buffer is late");
                    late = true;
                }
                Err(err) => {
                    warn!(error = %err, "a GPU write into an output buffer failed");
                    break FenceStatus::Failed;
                }
            }
        };
        // Dropping the write can still wait for the device after an error.
        // Keep the memory alive and leave the fence pending until then.
        drop(self.write);
        drop(self.memory);
        let _ = self.fence.0.set(status);
    }
}

/// The buffers that the stream allocates itself, and the thread that waits
/// for the device writes into them.
struct Allocated {
    allocator: Arc<dyn OutputMemoryAllocator>,
    buffers: OutputBuffers<dyn OutputMemory, WriteFence>,
    waiter: Option<Waiter>,
    started: Instant,
    last_write: Option<WritePath>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WritePath {
    Device,
    Cpu,
}

/// A thread that waits for each device write in turn and then calls the
/// stream's `ready` notifier, which wakes the PipeWire thread to queue the
/// finished buffers. Device writes on one queue finish in order.
struct Waiter(Sender<DeviceWrite>);

impl Waiter {
    fn spawn(ready: Arc<dyn Fn() + Send + Sync>) -> Option<Self> {
        let (writes, pending) = crossbeam_channel::unbounded::<DeviceWrite>();
        let thread = std::thread::Builder::new()
            .name("dp2-output-wait".into())
            .spawn(move || {
                for write in pending {
                    write.finish();
                    ready();
                }
            });
        match thread {
            Ok(_) => Some(Self(writes)),
            Err(err) => {
                warn!(error = %err, "could not start the output stream's waiter");
                None
            }
        }
    }

    fn wait_for(&self, write: Box<dyn PendingWrite>, memory: Arc<dyn OutputMemory>) -> WriteFence {
        let status = Arc::new(OnceLock::new());
        if let Err(err) = self.0.send(DeviceWrite {
            write,
            memory,
            fence: WriteFence(Arc::clone(&status)),
        }) {
            warn!("the output waiter stopped, so its pending write and buffer are leaked");
            std::mem::forget(err.0);
        }
        WriteFence(status)
    }
}

/// PipeWire virtual camera adapter implementing [`VideoSink`].
///
/// Create one with [`PipeWireConnection::open_output`]. Dropping it removes
/// the virtual camera node.
pub struct PipeWireVideoSink {
    info: SinkInfo,
    id: StreamId,
    /// Becomes false when the stream fails or disconnects.
    alive: Arc<AtomicBool>,
    connection: PipeWireConnection,
}

impl PipeWireVideoSink {
    pub(super) const fn new(
        info: SinkInfo,
        id: StreamId,
        alive: Arc<AtomicBool>,
        connection: PipeWireConnection,
    ) -> Self {
        Self {
            info,
            id,
            alive,
            connection,
        }
    }
}

impl VideoSink for PipeWireVideoSink {
    fn info(&self) -> SinkInfo {
        self.info.clone()
    }

    fn publish_frame(&mut self, frame: &VideoFrame) -> Result<(), SinkError> {
        if !self.alive.load(Ordering::Acquire) {
            return Err(SinkError::Disconnected);
        }
        self.connection
            .publish(self.id, frame.clone())
            .map_err(|_| SinkError::Disconnected)
    }

    fn forget_frame(&mut self) {
        self.connection.forget_frame(self.id);
    }
}

impl Drop for PipeWireVideoSink {
    fn drop(&mut self) {
        self.connection.close(self.id);
    }
}

/// What an output stream reports to the threads that use it.
pub(super) struct OutputSignals {
    /// Becomes false when the stream fails or disconnects.
    pub(super) alive: Arc<AtomicBool>,
    /// Whether a consumer reads the stream.
    pub(super) demand: Option<CameraDemand>,
}

/// Reports whether a consumer reads the stream, and that none does once the
/// stream is gone.
struct Reader(Option<CameraDemand>);

impl Reader {
    fn set(&self, reading: bool) {
        if let Some(demand) = &self.0 {
            demand.set_reading(reading);
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.set(false);
    }
}

struct OutputState {
    role: OutputRole,
    alive: Arc<AtomicBool>,
    reader: Reader,
    latest_frame: Option<Rc<VideoFrame>>,
    dimensions: Dimensions,
    format: PixelFormat,
    layout: Option<EncodedBuffer>,
    streaming: bool,
    mode: Option<VideoMode>,
    /// The stream's own buffers, when it allocates them.
    allocated: Option<Allocated>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputRole {
    Camera,
    Preview,
}

impl OutputRole {
    const fn scaling(self) -> Scaling {
        match self {
            Self::Camera => Scaling::Contain,
            Self::Preview => Scaling::Stretch,
        }
    }
}

/// A video output stream on the PipeWire thread.
pub(super) struct Output {
    config: PipeWireSinkConfig,
    offers: Vec<CameraModeOffer>,
    alive: Arc<AtomicBool>,
    _listener: StreamListener<()>,
    stream: StreamRc,
    // The stream still uses the allocated buffers while it disconnects.
    state: Rc<RefCell<OutputState>>,
}

impl Output {
    pub(super) fn node_id(&self) -> u32 {
        self.stream.node_id()
    }

    pub(super) fn role(&self) -> OutputRole {
        self.state.borrow().role
    }

    pub(super) fn node_name(&self) -> &str {
        &self.config.node_name
    }

    pub(super) fn active_mode(&self) -> Option<VideoMode> {
        let state = self.state.borrow();
        state.streaming.then_some(state.mode).flatten()
    }

    pub(super) fn update_camera_offers(&mut self, offers: &[CameraModeOffer]) {
        let state = self.state.borrow();
        if !self.config.mirror_source_modes || state.mode.is_some() || offers == self.offers {
            return;
        }
        drop(state);

        let result = CameraModeOffer::build_output_pods(&self.config, offers).and_then(|bytes| {
            let mut params = bytes
                .iter()
                .map(|bytes| Pod::from_bytes(bytes).ok_or(PipeWireError::InvalidPod))
                .collect::<Result<Vec<_>, _>>()?;
            self.stream
                .update_params(&mut params)
                .map_err(PipeWireError::Stream)
        });
        if let Err(error) = result {
            warn!(%error, "failed to update the virtual camera's formats");
        } else {
            self.offers = offers.to_vec();
        }
    }

    /// Whether the stream has failed or disconnected.
    pub(super) fn has_ended(&self) -> bool {
        !self.alive.load(Ordering::Acquire)
    }

    /// Queues the buffers whose device writes have finished.
    pub(super) fn complete_writes(&self) {
        let completions = {
            let mut state = self.state.borrow_mut();
            let Some(allocated) = state.allocated.as_mut() else {
                return;
            };
            allocated.buffers.poll()
        };
        queue_completed(&self.stream, &completions);
    }

    /// Forgets the latest frame, which the stream would send again to a
    /// consumer that starts reading.
    pub(super) fn forget_frame(&self) {
        self.state.borrow_mut().latest_frame = None;
    }

    /// Makes `frame` the frame that the stream sends next.
    pub(super) fn publish(&self, frame: Rc<VideoFrame>) {
        let streaming = {
            let mut state = self.state.borrow_mut();
            state.latest_frame = Some(frame);
            state.streaming
        };
        if streaming {
            send_latest_frame(&self.stream, &self.state);
        }
    }
}

/// The properties of the node that an output stream of `role` publishes.
fn node_properties(config: &PipeWireSinkConfig, role: OutputRole) -> PropertiesBox {
    let mut props = PropertiesBox::new();
    props.insert(*pw::keys::MEDIA_TYPE, "Video");
    props.insert(*pw::keys::MEDIA_CATEGORY, "Source");
    let (media_role, media_class) = match role {
        OutputRole::Camera => ("Camera", "Video/Source"),
        OutputRole::Preview => ("Production", "Stream/Output/Video"),
    };
    props.insert(*pw::keys::MEDIA_ROLE, media_role);
    props.insert(*pw::keys::MEDIA_CLASS, media_class);
    props.insert(*pw::keys::NODE_NAME, config.node_name.as_str());
    props.insert(
        *pw::keys::NODE_DESCRIPTION,
        config.node_description.as_str(),
    );
    props.insert(*pw::keys::NODE_VIRTUAL, "true");
    props.insert(*pw::keys::NODE_DRIVER, "true");
    props
}

/// Creates a virtual camera stream for `config`, which reports through
/// `signals`. With an `allocator`, the stream allocates its own buffers, as
/// DMA-BUFs where the consumer accepts them, and `ready` wakes the PipeWire
/// thread when a device write into one has finished.
pub(super) fn open(
    core: &pw::core::CoreRc,
    config: &PipeWireSinkConfig,
    role: OutputRole,
    signals: OutputSignals,
    camera_offers: &[CameraModeOffer],
    allocator: Option<Arc<dyn OutputMemoryAllocator>>,
    ready: Arc<dyn Fn() + Send + Sync>,
) -> Result<Output, PipeWireError> {
    let OutputSignals { alive, demand } = signals;
    let props = node_properties(config, role);

    let offers = match role {
        OutputRole::Camera => &[OutputFormat::Camera][..],
        OutputRole::Preview
            if allocator
                .as_ref()
                .is_some_and(|allocator| allocator.supports_dma_buf()) =>
        {
            &[OutputFormat::PreviewDmaBuf, OutputFormat::PreviewMemFd]
        }
        OutputRole::Preview => &[OutputFormat::PreviewMemFd],
    };
    let allocated = allocator.map(|allocator| Allocated {
        allocator,
        buffers: OutputBuffers::new(),
        waiter: Waiter::spawn(ready),
        started: Instant::now(),
        last_write: None,
    });
    let owns_buffers = allocated.is_some();
    let state = Rc::new(RefCell::new(OutputState {
        role,
        alive: Arc::clone(&alive),
        reader: Reader(demand),
        latest_frame: None,
        dimensions: config.dimensions,
        format: config.format,
        layout: None,
        streaming: false,
        mode: None,
        allocated,
    }));
    let stream =
        StreamRc::new(core.clone(), &config.node_name, props).map_err(PipeWireError::Stream)?;

    let mut listener = stream
        .add_local_listener_with_user_data(())
        .state_changed({
            let state = Rc::clone(&state);
            let alive = Arc::clone(&alive);
            move |stream, (), old, new| handle_state_changed(stream, &state, &alive, &old, new)
        })
        .param_changed({
            let state = Rc::clone(&state);
            move |stream, (), id, param| handle_param_changed(stream, &state, id, param)
        })
        .add_buffer({
            let state = Rc::clone(&state);
            move |_, (), buffer| handle_add_buffer(&state, buffer)
        })
        .remove_buffer({
            let state = Rc::clone(&state);
            move |_, (), buffer| {
                if let Some(allocated) = state.borrow_mut().allocated.as_mut() {
                    allocated.buffers.remove(buffer as usize);
                }
            }
        });
    if !owns_buffers {
        listener = listener.process({
            let state = Rc::clone(&state);
            move |stream, ()| handle_process(stream, &state)
        });
    }
    let listener = listener.register().map_err(PipeWireError::Stream)?;

    let pod_bytes = if role == OutputRole::Camera {
        CameraModeOffer::build_output_pods(config, camera_offers)?
    } else {
        offers
            .iter()
            .map(|&format| build_sink_format_pod(config, format))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut params = pod_bytes
        .iter()
        .map(|bytes| Pod::from_bytes(bytes).ok_or(PipeWireError::InvalidPod))
        .collect::<Result<Vec<_>, _>>()?;

    let flags = if owns_buffers {
        pw::stream::StreamFlags::DRIVER | pw::stream::StreamFlags::ALLOC_BUFFERS
    } else {
        pw::stream::StreamFlags::DRIVER | pw::stream::StreamFlags::MAP_BUFFERS
    };
    stream
        .connect(Direction::Output, None, flags, &mut params)
        .map_err(PipeWireError::Stream)?;

    Ok(Output {
        config: config.clone(),
        offers: camera_offers.to_vec(),
        state,
        alive,
        _listener: listener,
        stream,
    })
}

fn handle_state_changed(
    stream: &pw::stream::Stream,
    state: &RefCell<OutputState>,
    alive: &AtomicBool,
    old: &StreamState,
    new: StreamState,
) {
    debug!(?old, ?new, "PipeWire virtual camera stream state changed");
    match new {
        StreamState::Error(message) => {
            warn!(error = %message, "PipeWire virtual camera stream failed");
            alive.store(false, Ordering::Release);
        }
        StreamState::Unconnected => {
            info!("PipeWire virtual camera stream disconnected");
            alive.store(false, Ordering::Release);
        }
        StreamState::Streaming => {
            let (has_frame, owns_buffers) = {
                let mut state = state.borrow_mut();
                state.streaming = true;
                state.reader.set(true);
                (state.latest_frame.is_some(), state.allocated.is_some())
            };
            if owns_buffers {
                // The first explicit trigger disables PipeWire's implicit
                // trigger on queueing. Set the mode before queueing a buffer.
                let _ = stream.trigger_process();
            }
            if has_frame {
                send_latest_frame(stream, state);
            }
            return;
        }
        StreamState::Connecting | StreamState::Paused => {}
    }
    let mut state = state.borrow_mut();
    state.streaming = false;
    state.reader.set(false);
}

fn handle_param_changed(
    stream: &pw::stream::Stream,
    state: &RefCell<OutputState>,
    id: u32,
    param: Option<&Pod>,
) {
    if id != ParamType::Format.as_raw() {
        return;
    }
    let Some(param) = param else {
        state.borrow_mut().mode = None;
        return;
    };
    let Ok((media_type, media_subtype)) = parse_format(param) else {
        return;
    };
    if media_type != MediaType::Video || media_subtype != MediaSubtype::Raw {
        return;
    }
    let mut info = VideoInfoRaw::default();
    if info.parse(param).is_err() {
        return;
    }
    let size = info.size();
    let Ok(dimensions) = Dimensions::new(size.width, size.height) else {
        return;
    };
    let format = SpaVideoFormat::try_from(info.format())
        .and_then(PixelFormat::try_from)
        .unwrap_or(PixelFormat::Rgba8);
    let buffers = {
        let mut state = state.borrow_mut();
        let rate = info.framerate();
        state.mode = Some(VideoMode {
            dimensions,
            rate: FrameRate::new(rate.num, rate.denom),
        });
        state.dimensions = dimensions;
        state.format = format;
        if let Some(allocated) = state.allocated.as_mut() {
            allocated.last_write = None;
        }
        match state.role {
            OutputRole::Camera if state.allocated.is_some() => OutputBufferTypes::Either,
            OutputRole::Preview if info.flags().contains(VideoFlags::MODIFIER) => {
                OutputBufferTypes::DmaBuf
            }
            _ => OutputBufferTypes::SharedMemory,
        }
    };
    info!(
        width = dimensions.width(),
        height = dimensions.height(),
        ?format,
        "negotiated PipeWire virtual camera format"
    );
    let Ok((buf_bytes, layout)) = build_buffers_pod(dimensions, format, buffers) else {
        state.borrow_mut().layout = None;
        return;
    };
    let Some(pod) = Pod::from_bytes(&buf_bytes) else {
        return;
    };
    state.borrow_mut().layout = Some(layout);
    if let Err(err) = stream.update_params(&mut [pod]) {
        warn!(error = %err, "failed to update PipeWire sink buffer params");
    }
}

fn send_latest_frame(stream: &pw::stream::Stream, state: &RefCell<OutputState>) {
    if state.borrow().allocated.is_some() {
        write_allocated_buffer(stream, state);
        return;
    }
    let _ = stream.trigger_process();
}

fn handle_process(stream: &pw::stream::Stream, state: &RefCell<OutputState>) {
    let state = state.borrow();
    let Some(ref frame) = state.latest_frame else {
        return;
    };
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let datas = buffer.datas_mut();
    let Some(plane) = datas.first_mut() else {
        return;
    };
    let Some(slice) = plane.data() else {
        return;
    };
    let Some(layout) = state.layout else {
        return;
    };
    match encode_spa_frame_with_layout(
        frame,
        state.format,
        state.dimensions,
        layout,
        state.role.scaling(),
        slice,
    ) {
        Ok(encoded) => {
            let chunk = plane.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = i32::try_from(encoded.stride).unwrap_or(0);
            *chunk.size_mut() = u32::try_from(encoded.size).unwrap_or(0);
        }
        Err(err) => {
            warn!(error = %err, "failed to encode frame into PipeWire output buffer");
        }
    }
}

/// Allocates the memory for a buffer that PipeWire has just added to a stream
/// that allocates its own buffers, and fills the buffer's data with it: a
/// DMA-BUF when the consumer accepts one, and a memfd otherwise.
#[expect(
    unsafe_code,
    reason = "PipeWire hands the stream a raw buffer whose data the stream fills"
)]
fn handle_add_buffer(state: &RefCell<OutputState>, buffer: *mut pw::sys::pw_buffer) {
    let mut state = state.borrow_mut();
    let Some(EncodedBuffer { size, .. }) = state.layout else {
        return;
    };
    let role = state.role;
    let Some(allocated) = state.allocated.as_mut() else {
        return;
    };
    // SAFETY: PipeWire passes a valid buffer, and the buffers param asks for
    // one data plane, whose type field contains the data types that the
    // consumer accepts.
    let accepted = unsafe {
        let spa_buffer = (*buffer).buffer;
        if spa_buffer.is_null() || (*spa_buffer).n_datas == 0 {
            debug!("PipeWire added an output buffer without a data plane");
            return;
        }
        (*(*spa_buffer).datas).type_
    };
    debug!(accepted, "PipeWire added an output buffer");
    let dma_buf = accepted & (1 << spa::sys::SPA_DATA_DmaBuf) != 0;
    let memory = dma_buf
        .then(|| {
            allocated
                .allocator
                .allocate(OutputKind::DmaBuf, "dp2-output", size)
        })
        .flatten()
        .or_else(|| {
            let accepts_memfd = accepted & (1 << spa::sys::SPA_DATA_MemFd) != 0;
            if role == OutputRole::Preview && !accepts_memfd {
                return None;
            }
            allocated
                .allocator
                .allocate(OutputKind::MemFd, "dp2-output", size)
        });
    let Some(memory) = memory else {
        warn!("could not allocate an output buffer");
        if role == OutputRole::Preview {
            state.alive.store(false, Ordering::Release);
        }
        return;
    };
    let Ok(maxsize) = u32::try_from(memory.len()) else {
        return;
    };
    let data_type = match memory.kind() {
        OutputKind::DmaBuf => spa::sys::SPA_DATA_DmaBuf,
        OutputKind::MemFd => spa::sys::SPA_DATA_MemFd,
    };
    // SAFETY: as above; the memory outlives the buffer, because the table
    // keeps it until PipeWire removes the buffer and every frame in flight
    // keeps it until its write finishes.
    unsafe {
        let data = &mut *(*(*buffer).buffer).datas;
        data.type_ = data_type;
        data.flags = spa::sys::SPA_DATA_FLAG_READWRITE | spa::sys::SPA_DATA_FLAG_MAPPABLE;
        data.fd = i64::from(memory.fd().as_raw_fd());
        data.mapoffset = 0;
        data.maxsize = maxsize;
        data.data = std::ptr::null_mut();
    }
    debug!(kind = ?memory.kind(), size = memory.len(), "allocated an output buffer");
    allocated.buffers.add(buffer as usize, memory);
}

/// Writes the latest frame into a buffer that the stream allocated: on the
/// device when the memory can take the frame there, and on the CPU otherwise.
/// A CPU write queues the buffer at once; a device write queues it when the
/// waiter reports that it has finished.
#[expect(
    unsafe_code,
    reason = "the stream keeps raw buffers dequeued until their device writes finish"
)]
fn write_allocated_buffer(stream: &pw::stream::Stream, state: &RefCell<OutputState>) {
    let mut state = state.borrow_mut();
    let Some(frame) = state.latest_frame.clone() else {
        return;
    };
    let (role, format, dimensions) = (state.role, state.format, state.dimensions);
    let Some(layout @ EncodedBuffer { stride, size }) = state.layout else {
        return;
    };
    let Some(allocated) = state.allocated.as_mut() else {
        return;
    };
    // SAFETY: the stream is connected and allocates its own buffers.
    let raw = unsafe { stream.dequeue_raw_buffer() };
    if raw.is_null() {
        return;
    }
    let now = allocated.started.elapsed();
    let Some((key, memory)) = allocated.buffers.lease(raw as usize, now) else {
        // SAFETY: the buffer was dequeued above, so giving it back is valid.
        unsafe {
            set_chunk(raw, 0, 0, true);
            stream.queue_raw_buffer(raw);
        }
        drop(state);
        let _ = stream.trigger_process();
        return;
    };

    if let Some(waiter) = &allocated.waiter
        && let Some(write) = match role {
            OutputRole::Camera => memory.write_on_device(&frame, dimensions, format, stride),
            OutputRole::Preview => {
                memory.write_preview_on_device(&frame, dimensions, format, stride)
            }
        }
        .unwrap_or_else(|err| {
            warn!(error = %err, "a GPU write into an output buffer could not start");
            None
        })
    {
        if allocated.last_write.replace(WritePath::Device) != Some(WritePath::Device) {
            debug!(
                node = stream.name(),
                ?format,
                stride,
                kind = ?memory.kind(),
                "the virtual camera receives frames from the GPU without a CPU copy"
            );
        }
        // SAFETY: the buffer is dequeued and belongs to this stream.
        unsafe { set_chunk(raw, stride, size, false) };
        let fence = waiter.wait_for(write, Arc::clone(&memory));
        let completions = allocated
            .buffers
            .submit(key, fence, memory, Box::new(()), now);
        drop(state);
        queue_completed(stream, &completions);
        return;
    }

    let mut encoded = None;
    if role != OutputRole::Preview || memory.kind() == OutputKind::MemFd || frame.device().is_none()
    {
        if allocated.last_write.replace(WritePath::Cpu) != Some(WritePath::Cpu) {
            debug!(
                node = stream.name(),
                ?format,
                stride,
                kind = ?memory.kind(),
                "encoding virtual camera frames on the CPU"
            );
        }
        let thumbnail = (role == OutputRole::Preview)
            .then(|| frame.device().and_then(dp2_core::DeviceFrame::thumbnail))
            .flatten()
            .filter(|thumbnail| thumbnail.dimensions() == dimensions)
            .map(|thumbnail| {
                VideoFrame::on_device(thumbnail, frame.timestamp_ns(), frame.sequence())
            });
        let frame = thumbnail.as_ref().unwrap_or(&frame);
        memory.write_with(&mut |bytes| match encode_spa_frame_with_layout(
            frame,
            format,
            dimensions,
            layout,
            role.scaling(),
            bytes,
        ) {
            Ok(done) => encoded = Some((done.stride, done.size)),
            Err(err) => warn!(error = %err, "failed to encode a frame into an output buffer"),
        });
    }
    if role == OutputRole::Preview && encoded.is_none() {
        state.alive.store(false, Ordering::Release);
    }
    let (stride, size) = encoded.unwrap_or((0, 0));
    // SAFETY: the buffer is dequeued and belongs to this stream.
    unsafe {
        set_chunk(raw, stride, size, encoded.is_none());
        stream.queue_raw_buffer(raw);
    }
    drop(state);
    let _ = stream.trigger_process();
}

/// Queues the buffers whose device writes completed. A buffer whose write
/// failed goes back marked as corrupted, so the consumer can skip it.
#[expect(
    unsafe_code,
    reason = "completed buffers are raw buffers that the stream dequeued"
)]
fn queue_completed(stream: &pw::stream::Stream, completions: &[Completion]) {
    for completion in completions {
        let raw = match completion {
            Completion::Queue(id) => *id as *mut pw::sys::pw_buffer,
            Completion::Failed(key) => {
                let raw = key.id as *mut pw::sys::pw_buffer;
                // SAFETY: the buffer is still dequeued, because its write was
                // in flight, and PipeWire has not removed it.
                unsafe { set_chunk(raw, 0, 0, true) };
                raw
            }
            Completion::Removed(_) => continue,
        };
        // SAFETY: the stream dequeued the buffer and has not queued it since.
        unsafe { stream.queue_raw_buffer(raw) };
        if stream.state() == StreamState::Streaming {
            let _ = stream.trigger_process();
        }
    }
}

/// Describes the frame in a dequeued buffer's only data plane.
///
/// # Safety
///
/// `raw` must be a buffer that the stream has dequeued and not yet queued.
#[expect(unsafe_code, reason = "the chunk belongs to a raw PipeWire buffer")]
unsafe fn set_chunk(raw: *mut pw::sys::pw_buffer, stride: usize, size: usize, corrupted: bool) {
    // SAFETY: the caller guarantees that the buffer is valid and dequeued,
    // and every buffer of this stream has one data plane with a chunk.
    unsafe {
        let chunk = &mut *(*(*(*raw).buffer).datas).chunk;
        chunk.offset = 0;
        chunk.stride = i32::try_from(stride).unwrap_or(0);
        chunk.size = u32::try_from(size).unwrap_or(0);
        chunk.flags = if corrupted {
            spa::sys::SPA_CHUNK_FLAG_CORRUPTED.cast_signed()
        } else {
            0
        };
    }
}
