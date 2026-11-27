// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "a stream that allocates its own buffers fills in PipeWire's raw buffer structures"
)]

use std::{
    cell::RefCell,
    collections::HashMap,
    os::fd::{AsFd, AsRawFd, OwnedFd},
    rc::Rc,
    time::Duration,
};

use pipewire::{
    self as pw,
    loop_::Signal,
    properties::PropertiesBox,
    spa::{self, param::ParamType, pod::Pod, utils::Direction},
    stream::{StreamFlags, StreamRc, StreamState},
};
use tracing::{info, warn};

use super::{
    pods::{self, Frame},
    udmabuf::Udmabuf,
};
use crate::{CameraConfig, CameraError, privacy::Shutter};

/// The DMA-BUFs behind the stream's buffers, by the address of PipeWire's
/// `pw_buffer`.
type Buffers = Rc<RefCell<HashMap<usize, Udmabuf>>>;

/// Runs the camera until the process ends.
///
/// # Errors
///
/// Returns an error when `/dev/udmabuf` cannot be opened or PipeWire refuses
/// the stream.
///
/// # Examples
///
/// ```no_run
/// use std::num::NonZeroU32;
///
/// use dp2_test_camera::{CameraConfig, CameraFormat, ColourBars, run};
///
/// run(&CameraConfig {
///     node_name: "dp2-test-camera".to_owned(),
///     bars: ColourBars::new(320, 180),
///     format: CameraFormat::Bgra,
///     frames_per_second: NonZeroU32::new(30).expect("30 is not zero"),
/// })?;
/// # Ok::<(), dp2_test_camera::CameraError>(())
/// ```
pub fn run(config: &CameraConfig) -> Result<(), CameraError> {
    pw::init();
    let device = Rc::new(super::udmabuf::open_device()?);
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let shutter = Rc::new(RefCell::new(Shutter::new(config.frames_per_second)));
    // The loop blocks the signal only in this thread, so register it before
    // the context starts threads that would otherwise inherit the default
    // action and end the process.
    let _toggle = mainloop.loop_().add_signal_local(Signal::USR1, {
        let shutter = Rc::clone(&shutter);
        move || {
            let mut shutter = shutter.borrow_mut();
            shutter.toggle();
            info!(closed = shutter.is_closed(), "toggled the privacy shutter");
        }
    });
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_rc(None)?;

    let mut props = PropertiesBox::new();
    props.insert(*pw::keys::MEDIA_TYPE, "Video");
    props.insert(*pw::keys::MEDIA_CATEGORY, "Source");
    props.insert(*pw::keys::MEDIA_ROLE, "Camera");
    props.insert(*pw::keys::MEDIA_CLASS, "Video/Source");
    props.insert(*pw::keys::NODE_NAME, config.node_name.as_str());
    props.insert(*pw::keys::NODE_DESCRIPTION, "dp2 test camera");
    props.insert(*pw::keys::NODE_DRIVER, "true");
    let stream = StreamRc::new(core, &config.node_name, props)?;

    let bars = config.bars;
    let frame = Rc::new(Frame::new(config)?);
    let buffer_params = pods::buffers(config, &frame)?;
    let buffers: Buffers = Rc::default();
    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(|_, (), old, new| {
            info!(?old, ?new, "test camera stream state changed");
            if let StreamState::Error(message) = new {
                warn!(error = %message, "test camera stream failed");
            }
        })
        .param_changed(move |stream, (), id, param| {
            if id != ParamType::Format.as_raw() || param.is_none() {
                return;
            }
            let Some(pod) = Pod::from_bytes(&buffer_params) else {
                return;
            };
            if let Err(err) = stream.update_params(&mut [pod]) {
                warn!(error = %err, "could not send the buffer params");
            }
        })
        .add_buffer({
            let buffers = Rc::clone(&buffers);
            let device = Rc::clone(&device);
            let frame = Rc::clone(&frame);
            move |_, (), buffer| add_buffer(buffer, &device, &frame, &buffers)
        })
        .remove_buffer({
            let buffers = Rc::clone(&buffers);
            move |_, (), buffer| {
                buffers.borrow_mut().remove(&(buffer as usize));
            }
        })
        .process({
            let frame = Rc::clone(&frame);
            move |stream, ()| queue_frame(stream, &frame)
        })
        .register()?;

    let format = pods::format(config)?;
    let format = Pod::from_bytes(&format).ok_or(CameraError::FrameTooLarge {
        width: bars.width(),
        height: bars.height(),
    })?;
    stream.connect(
        Direction::Output,
        None,
        StreamFlags::DRIVER | StreamFlags::ALLOC_BUFFERS,
        &mut [format],
    )?;

    let timer = mainloop.loop_().add_timer({
        let stream = stream.clone();
        let shutter = Rc::clone(&shutter);
        move |_| {
            if shutter.borrow_mut().tick() {
                let _ = stream.trigger_process();
            }
        }
    });
    let interval = Duration::from_secs(1) / config.frames_per_second.get();
    timer
        .update_timer(Some(interval), Some(interval))
        .into_sync_result()?;

    info!(node = config.node_name, "test camera ready");
    mainloop.run();
    Ok(())
}

/// Creates a DMA-BUF for PipeWire's `buffer`, writes `frame` into it, and
/// makes it the buffer's only data plane.
fn add_buffer(buffer: *mut pw::sys::pw_buffer, device: &OwnedFd, frame: &Frame, buffers: &Buffers) {
    let mut udmabuf = match Udmabuf::new(device.as_fd(), frame.bytes.len()) {
        Ok(udmabuf) => udmabuf,
        Err(err) => {
            warn!(error = %err, "could not create a udmabuf for a buffer");
            return;
        }
    };
    udmabuf.bytes_mut()[..frame.bytes.len()].copy_from_slice(&frame.bytes);
    let Ok(maxsize) = u32::try_from(udmabuf.len()) else {
        return;
    };
    // SAFETY: PipeWire passes a valid buffer, and the buffers param asked
    // for one data plane, so `datas` has at least one element.
    unsafe {
        let spa_buffer = (*buffer).buffer;
        if (*spa_buffer).n_datas == 0 {
            return;
        }
        let data = &mut *(*spa_buffer).datas;
        data.type_ = spa::sys::SPA_DATA_DmaBuf;
        data.flags = spa::sys::SPA_DATA_FLAG_READWRITE | spa::sys::SPA_DATA_FLAG_MAPPABLE;
        data.fd = i64::from(udmabuf.dmabuf().as_raw_fd());
        data.mapoffset = 0;
        data.maxsize = maxsize;
        data.data = std::ptr::null_mut();
    }
    buffers.borrow_mut().insert(buffer as usize, udmabuf);
}

/// Queues the next buffer with a whole frame in it. The bars never change,
/// so the frame is already there.
fn queue_frame(stream: &pw::stream::Stream, frame: &Frame) {
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let Some(data) = buffer.datas_mut().first_mut() else {
        return;
    };
    let chunk = data.chunk_mut();
    *chunk.offset_mut() = 0;
    *chunk.size_mut() = u32::try_from(frame.bytes.len()).unwrap_or(0);
    *chunk.stride_mut() = i32::try_from(frame.stride).unwrap_or(0);
}
