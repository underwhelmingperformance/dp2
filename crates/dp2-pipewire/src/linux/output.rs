// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::RefCell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use dp2_core::{Dimensions, PixelFormat, SinkError, SinkInfo, VideoFrame, VideoSink};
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
        video::VideoInfoRaw,
    },
    pod::Pod,
    utils::Direction,
};
use tracing::{debug, info, warn};

use super::{
    connection::{PipeWireConnection, StreamId},
    pods::{build_buffers_pod, build_sink_format_pod},
};
use crate::{PipeWireError, PipeWireSinkConfig, SpaVideoFormat, encode_spa_frame};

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
}

impl Drop for PipeWireVideoSink {
    fn drop(&mut self) {
        self.connection.close(self.id);
    }
}

struct OutputState {
    latest_frame: Option<Rc<VideoFrame>>,
    dimensions: Dimensions,
    format: PixelFormat,
    streaming: bool,
}

/// A virtual camera stream on the PipeWire thread.
pub(super) struct Output {
    node_name: String,
    state: Rc<RefCell<OutputState>>,
    alive: Arc<AtomicBool>,
    _listener: StreamListener<()>,
    stream: StreamRc,
}

impl Output {
    pub(super) fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Whether the stream has failed or disconnected.
    pub(super) fn has_ended(&self) -> bool {
        !self.alive.load(Ordering::Acquire)
    }

    /// Makes `frame` the frame that the stream sends next.
    pub(super) fn publish(&self, frame: Rc<VideoFrame>) {
        let streaming = {
            let mut state = self.state.borrow_mut();
            state.latest_frame = Some(frame);
            state.streaming
        };
        if streaming {
            let _ = self.stream.trigger_process();
        }
    }
}

/// Creates a virtual camera stream for `config`. `alive` becomes false when
/// the stream fails or disconnects.
pub(super) fn open(
    core: &pw::core::CoreRc,
    config: &PipeWireSinkConfig,
    alive: Arc<AtomicBool>,
) -> Result<Output, PipeWireError> {
    let mut props = PropertiesBox::new();
    props.insert(*pw::keys::MEDIA_TYPE, "Video");
    props.insert(*pw::keys::MEDIA_CATEGORY, "Source");
    props.insert(*pw::keys::MEDIA_ROLE, "Camera");
    props.insert(*pw::keys::MEDIA_CLASS, "Video/Source");
    props.insert(*pw::keys::NODE_NAME, config.node_name.as_str());
    props.insert(
        *pw::keys::NODE_DESCRIPTION,
        config.node_description.as_str(),
    );
    props.insert(*pw::keys::NODE_VIRTUAL, "true");
    props.insert(*pw::keys::NODE_DRIVER, "true");

    let stream = StreamRc::new(core.clone(), &config.node_name, props)
        .map_err(|e| PipeWireError::Stream(e.to_string()))?;

    let state = Rc::new(RefCell::new(OutputState {
        latest_frame: None,
        dimensions: config.dimensions,
        format: config.format,
        streaming: false,
    }));

    let listener = stream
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
        .process({
            let state = Rc::clone(&state);
            move |stream, ()| handle_process(stream, &state)
        })
        .register()
        .map_err(|e| PipeWireError::Stream(e.to_string()))?;

    let pod_bytes = build_sink_format_pod(config)?;
    let pod = Pod::from_bytes(&pod_bytes)
        .ok_or_else(|| PipeWireError::Pod("failed to construct sink format pod".into()))?;
    let mut params = [pod];

    stream
        .connect(
            Direction::Output,
            None,
            pw::stream::StreamFlags::DRIVER | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut params,
        )
        .map_err(|e| PipeWireError::Stream(e.to_string()))?;

    Ok(Output {
        node_name: config.node_name.clone(),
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
            let has_frame = {
                let mut state = state.borrow_mut();
                state.streaming = true;
                state.latest_frame.is_some()
            };
            if has_frame {
                let _ = stream.trigger_process();
            }
            return;
        }
        StreamState::Connecting | StreamState::Paused => {}
    }
    state.borrow_mut().streaming = false;
}

fn handle_param_changed(
    stream: &pw::stream::Stream,
    state: &RefCell<OutputState>,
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
    {
        let mut state = state.borrow_mut();
        state.dimensions = dimensions;
        state.format = format;
    }
    info!(
        width = dimensions.width(),
        height = dimensions.height(),
        ?format,
        "negotiated PipeWire virtual camera format"
    );
    if let Ok(buf_bytes) = build_buffers_pod(dimensions, format)
        && let Some(pod) = Pod::from_bytes(&buf_bytes)
    {
        let mut params = [pod];
        if let Err(err) = stream.update_params(&mut params) {
            warn!(error = %err, "failed to update PipeWire sink buffer params");
        }
    }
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
    match encode_spa_frame(frame, state.format, state.dimensions, slice) {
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
