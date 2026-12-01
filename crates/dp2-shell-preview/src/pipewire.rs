// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::c_void,
    io::Cursor,
    os::fd::{AsRawFd, BorrowedFd, RawFd},
    rc::Rc,
    time::{Duration, Instant},
};

use glib::translate::{IntoGlib, from_glib};
use pipewire::{self as pw, spa};
use rustix::fs::{SealFlags, fcntl_get_seals, fstat};
use spa::{
    param::{
        ParamType,
        format::{FormatProperties, MediaSubtype, MediaType},
        format_utils::parse_format,
        video::{VideoFlags, VideoInfoRaw},
    },
    pod::{ChoiceValue, Object, Pod, Property, PropertyFlags, Value, serialize::PodSerializer},
    utils::{Choice, ChoiceEnum, ChoiceFlags, Rectangle, SpaTypes},
};

use super::{
    bindings,
    layout::Plane,
    texture::{self, Context, Fence, Format, Texture, TextureError},
};

const MAX_BUFFERS_PER_DISPATCH: usize = 64;

#[derive(Debug, thiserror::Error)]
pub(super) enum StreamError {
    #[error("PipeWire failed: {0}")]
    PipeWire(#[from] pw::Error),
    #[error("the PipeWire connection ended")]
    Disconnected,
    #[error("PipeWire rejected the preview stream: {0}")]
    State(String),
    #[error("the PipeWire preview format is unsupported")]
    Format,
    #[error("the PipeWire preview buffer has an invalid packed plane")]
    Buffer,
    #[error("could not build the PipeWire preview parameters")]
    Parameters,
    #[error("could not read the PipeWire preview buffer: {0}")]
    Read(#[from] rustix::io::Errno),
    #[error("could not allocate preview pixels: {0}")]
    Allocate(#[from] std::collections::TryReserveError),
    #[error("the preview GPU fence did not signal")]
    FenceTimeout,
    #[error(transparent)]
    Texture(#[from] TextureError),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Negotiated {
    format: Format,
    dma_buf: bool,
}

impl Negotiated {
    fn parse(param: &Pod) -> Result<Self, StreamError> {
        if parse_format(param).ok() != Some((MediaType::Video, MediaSubtype::Raw)) {
            return Err(StreamError::Format);
        }
        let mut info = VideoInfoRaw::default();
        info.parse(param).or(Err(StreamError::Format))?;
        let dma_buf = info.flags().contains(VideoFlags::MODIFIER);
        if info
            .flags()
            .contains(VideoFlags::MODIFIER_FIXATION_REQUIRED)
            || (dma_buf && info.modifier() != 0)
        {
            return Err(StreamError::Format);
        }
        let size = info.size();
        let format =
            Format::new(size.width, size.height, info.format()).ok_or(StreamError::Format)?;
        Ok(Self { format, dma_buf })
    }

    fn buffers(self) -> Result<Vec<u8>, StreamError> {
        let data_type = if self.dma_buf {
            spa::sys::SPA_DATA_DmaBuf
        } else {
            spa::sys::SPA_DATA_MemFd
        };
        pod_bytes(spa::pod::object!(
            SpaTypes::ObjectParamBuffers,
            ParamType::Buffers,
            Property::new(spa::sys::SPA_PARAM_BUFFERS_blocks, Value::Int(1)),
            Property::new(
                spa::sys::SPA_PARAM_BUFFERS_dataType,
                // A fixed integer must equal the producer's entire mask. A
                // flag choice lets PipeWire intersect the two masks.
                Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Flags {
                        default: 1 << data_type,
                        flags: Vec::new(),
                    },
                )))
            ),
        ))
    }
}

fn offers(size: Rectangle, dma_buf: bool) -> Result<Vec<Vec<u8>>, StreamError> {
    let transports = if dma_buf {
        &[true, false][..]
    } else {
        &[false]
    };
    let mut params = Vec::new();
    for &dma in transports {
        for layout in Format::LAYOUTS {
            let mut offer = spa::pod::object!(
                SpaTypes::ObjectParamFormat,
                ParamType::EnumFormat,
                spa::pod::property!(FormatProperties::MediaType, Id, MediaType::Video),
                spa::pod::property!(FormatProperties::MediaSubtype, Id, MediaSubtype::Raw),
                spa::pod::property!(FormatProperties::VideoFormat, Id, layout),
                spa::pod::property!(FormatProperties::VideoSize, Rectangle, size),
            );
            if dma {
                offer.properties.push(Property {
                    key: FormatProperties::VideoModifier.as_raw(),
                    flags: PropertyFlags::MANDATORY,
                    value: Value::Long(0),
                });
            }
            params.push(pod_bytes(offer)?);
        }
    }
    Ok(params)
}

fn pod_bytes(object: Object) -> Result<Vec<u8>, StreamError> {
    let (cursor, _) = PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(object))
        .or(Err(StreamError::Parameters))?;
    Ok(cursor.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Buffer(*mut pw::sys::pw_buffer);

impl Buffer {
    #[expect(
        unsafe_code,
        reason = "PipeWire buffers stay dequeued while Cogl samples them"
    )]
    fn dequeue(stream: &pw::stream::Stream) -> Option<Self> {
        // SAFETY: This runs on the stream's main loop after dispatching it.
        let raw = unsafe { stream.dequeue_raw_buffer() };
        (!raw.is_null()).then_some(Self(raw))
    }

    #[expect(
        unsafe_code,
        reason = "the buffer is tracked until it is queued or removed"
    )]
    fn release(self, stream: &pw::stream::Stream) {
        // SAFETY: State keeps only dequeued buffers and forgets them on
        // removal.
        unsafe { stream.queue_raw_buffer(self.0) };
    }

    #[expect(
        unsafe_code,
        reason = "the preview reads metadata from the dequeued SPA plane"
    )]
    fn descriptor(self, negotiated: Negotiated) -> Result<Option<Descriptor>, StreamError> {
        // SAFETY: The loop has dequeued this buffer and has yet to queue or
        // remove it.
        let raw = unsafe { (*self.0).buffer.as_ref() }.ok_or(StreamError::Buffer)?;
        if raw.n_datas != 1 {
            return Err(StreamError::Buffer);
        }
        // SAFETY: PipeWire reports one data plane in the array owned by this
        // buffer.
        let data = unsafe { raw.datas.as_ref() }.ok_or(StreamError::Buffer)?;
        // SAFETY: PipeWire owns the chunk for the lifetime of the plane.
        let chunk = unsafe { data.chunk.as_ref() }.ok_or(StreamError::Buffer)?;
        let invalid = spa::sys::SPA_CHUNK_FLAG_CORRUPTED | spa::sys::SPA_CHUNK_FLAG_EMPTY;
        if chunk.size == 0 || chunk.flags.cast_unsigned() & invalid != 0 {
            return Ok(None);
        }
        let expected_type = if negotiated.dma_buf {
            spa::sys::SPA_DATA_DmaBuf
        } else {
            spa::sys::SPA_DATA_MemFd
        };
        if data.type_ != expected_type {
            return Err(StreamError::Buffer);
        }
        let format = negotiated.format;
        let plane = Plane::packed(
            format.row_bytes().ok_or(StreamError::Format)?,
            u32::try_from(format.height).or(Err(StreamError::Format))?,
            chunk.offset,
            chunk.stride,
            chunk.size,
            data.maxsize,
        )
        .ok_or(StreamError::Buffer)?;
        let fd = RawFd::try_from(data.fd).or(Err(StreamError::Buffer))?;
        if fd < 0 {
            return Err(StreamError::Buffer);
        }
        Ok(Some(Descriptor {
            fd,
            map_offset: data.mapoffset,
            plane,
        }))
    }
}

#[derive(PartialEq, Eq)]
struct Descriptor {
    fd: RawFd,
    map_offset: u32,
    plane: Plane,
}

impl Descriptor {
    #[expect(unsafe_code, reason = "PipeWire owns the dequeued buffer's descriptor")]
    fn checked_fd(&self, dma_buf: bool) -> Result<BorrowedFd<'_>, StreamError> {
        // SAFETY: The descriptor is used only while its PipeWire buffer is
        // dequeued, on the thread that dispatches buffer removal.
        let fd = unsafe { BorrowedFd::borrow_raw(self.fd) };
        if !dma_buf && !fcntl_get_seals(fd)?.contains(SealFlags::SHRINK) {
            return Err(StreamError::Buffer);
        }
        let size = u64::try_from(fstat(fd)?.st_size).or(Err(StreamError::Buffer))?;
        if u64::from(self.map_offset) + u64::from(self.plane.end) > size {
            return Err(StreamError::Buffer);
        }
        Ok(fd)
    }

    fn upload(
        &self,
        format: Format,
        texture: &Texture,
        pixels: &mut Vec<u8>,
    ) -> Result<(), StreamError> {
        let fd = self.checked_fd(false)?;
        let start = u64::from(self.map_offset) + u64::from(self.plane.offset);
        let len = (self.plane.end - self.plane.offset) as usize;
        pixels.try_reserve(len.saturating_sub(pixels.len()))?;
        pixels.resize(len, 0);
        if rustix::io::pread(fd, pixels.as_mut_slice(), start)? != len {
            return Err(StreamError::Buffer);
        }
        texture::upload(texture, format, self.plane.stride, pixels)?;
        Ok(())
    }
}

struct Retired {
    buffers: [Option<Buffer>; 2],
    fence: Fence,
    since: Instant,
}

#[derive(Default)]
struct Frames {
    negotiated: Option<Negotiated>,
    pending: Option<Buffer>,
    displayed: Option<Buffer>,
    retired: Vec<Retired>,
    imports: HashMap<Buffer, (Descriptor, Texture)>,
    upload: Option<(Format, Texture)>,
    pixels: Vec<u8>,
    error: Option<StreamError>,
    imported: u64,
    dma_imports: u64,
    uploads: u64,
}

impl Frames {
    fn remove(&mut self, buffer: Buffer) {
        if self.pending == Some(buffer) {
            self.pending = None;
        }
        if self.displayed == Some(buffer) {
            self.displayed = None;
            self.error = Some(StreamError::Disconnected);
        }
        self.imports.remove(&buffer);
        self.retired.retain_mut(|retired| {
            for slot in &mut retired.buffers {
                if *slot == Some(buffer) {
                    *slot = None;
                }
            }
            retired.buffers.iter().any(Option::is_some)
        });
    }

    fn render(
        &mut self,
        stream: &pw::stream::Stream,
        context: &Context,
    ) -> Result<Option<Texture>, StreamError> {
        let Some(buffer) = self.pending.take() else {
            return Ok(None);
        };
        let result = self.texture(context, buffer);
        if result.as_ref().is_ok_and(Option::is_some)
            && self.negotiated.is_some_and(|format| format.dma_buf)
        {
            self.pending = Some(buffer);
        } else {
            buffer.release(stream);
        }
        result
    }

    fn texture(
        &mut self,
        context: &Context,
        buffer: Buffer,
    ) -> Result<Option<Texture>, StreamError> {
        let Some(negotiated) = self.negotiated else {
            return Ok(None);
        };
        let Some(descriptor) = buffer.descriptor(negotiated)? else {
            return Ok(None);
        };
        context.check_current()?;
        let format = negotiated.format;
        if negotiated.dma_buf {
            let texture = match self.imports.get(&buffer) {
                Some((cached, texture)) if *cached == descriptor => texture.clone(),
                _ => {
                    let fd = descriptor.checked_fd(true)?;
                    let texture = context.import(
                        format,
                        descriptor.plane,
                        fd.as_raw_fd(),
                        descriptor.map_offset,
                    )?;
                    self.imports.insert(buffer, (descriptor, texture.clone()));
                    self.dma_imports = self.dma_imports.saturating_add(1);
                    texture
                }
            };
            self.imported = self.imported.saturating_add(1);
            return Ok(Some(texture));
        }
        let texture = match &self.upload {
            Some((previous, texture)) if *previous == format => texture.clone(),
            _ => {
                let texture = context.allocate(format)?;
                self.upload = Some((format, texture.clone()));
                texture
            }
        };
        descriptor.upload(format, &texture, &mut self.pixels)?;
        self.uploads = self.uploads.saturating_add(1);
        Ok(Some(texture))
    }
}

pub(super) enum Update {
    Unchanged,
    Frame(Texture),
}

pub(super) struct Session {
    _listener: pw::stream::StreamListener<Rc<RefCell<Frames>>>,
    stream: pw::stream::StreamRc,
    loop_: pw::loop_::LoopRc,
    frames: Rc<RefCell<Frames>>,
    context: Context,
    fence_polling: Cell<bool>,
}

impl Session {
    pub(super) fn new(
        serial: u64,
        width: u32,
        height: u32,
        context: Context,
    ) -> Result<Rc<Self>, StreamError> {
        if !Format::dimensions_supported(width, height) {
            return Err(StreamError::Format);
        }
        let size = Rectangle { width, height };
        let dma_buf = context.supports_dma_buf();
        let params = offers(size, dma_buf)?;
        let mut params = params
            .iter()
            .map(|bytes| Pod::from_bytes(bytes).ok_or(StreamError::Parameters))
            .collect::<Result<Vec<_>, _>>()?;
        pw::init();
        let loop_ = pw::loop_::LoopRc::new(None)?;
        let properties = pw::properties::properties! { "module.rt" => "false" };
        let core = pw::context::ContextRc::new(&loop_, Some(properties))?.connect_rc(None)?;
        let stream = pw::stream::StreamRc::new(
            core,
            "dp2-shell-module-preview",
            pw::properties::properties! {
                *pw::keys::MEDIA_TYPE => "Video",
                *pw::keys::MEDIA_CATEGORY => "Capture",
                *pw::keys::TARGET_OBJECT => serial.to_string(),
            },
        )?;
        let frames = Rc::new(RefCell::new(Frames::default()));
        let listener = stream
            .add_local_listener_with_user_data(frames.clone())
            .state_changed(|_, frames, _, state| {
                let error = match state {
                    pw::stream::StreamState::Error(message) => StreamError::State(message),
                    pw::stream::StreamState::Unconnected => StreamError::Disconnected,
                    _ => return,
                };
                frames.borrow_mut().error = Some(error);
            })
            .param_changed(move |stream, frames, id, param| {
                if id == ParamType::Format.as_raw() {
                    let result = negotiate(stream, param, size, dma_buf);
                    let mut frames = frames.borrow_mut();
                    match result {
                        Ok(format)
                            if frames.negotiated.is_none() || frames.negotiated == format =>
                        {
                            frames.negotiated = format;
                        }
                        Ok(_) => frames.error = Some(StreamError::Format),
                        Err(error) => frames.error = Some(error),
                    }
                }
            })
            .remove_buffer(|_, frames, raw| frames.borrow_mut().remove(Buffer(raw)))
            .register()?;
        stream.connect(
            spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::DONT_RECONNECT,
            &mut params,
        )?;
        Ok(Rc::new(Self {
            _listener: listener,
            stream,
            loop_,
            frames,
            context,
            fence_polling: Cell::new(false),
        }))
    }

    pub(super) fn watch(
        &self,
        callback: impl Fn(bool) -> glib::ControlFlow + 'static,
    ) -> glib::SourceId {
        watch_fd(self.loop_.fd().as_raw_fd(), callback)
    }

    pub(super) fn dispatch(&self) -> Result<Update, StreamError> {
        if self.loop_.iterate(pw::loop_::Timeout::None) < 0 {
            return Err(StreamError::Disconnected);
        }
        let mut frames = self.frames.borrow_mut();
        if let Some(error) = frames.error.take() {
            return Err(error);
        }
        // PipeWire allows dequeuing outside the process callback. The loop
        // can invoke that callback on a data thread if configuration moves
        // the node there.
        for _ in 0..MAX_BUFFERS_PER_DISPATCH {
            let Some(buffer) = Buffer::dequeue(&self.stream) else {
                break;
            };
            if let Some(previous) = frames.pending.replace(buffer) {
                previous.release(&self.stream);
            }
        }
        if let Some(texture) = frames.render(&self.stream, &self.context)? {
            return Ok(Update::Frame(texture));
        }
        Ok(Update::Unchanged)
    }

    pub(super) fn swapped(self: &Rc<Self>) -> Result<(), StreamError> {
        let mut frames = self.frames.borrow_mut();
        let pending = frames.pending.take();
        let old = std::mem::replace(&mut frames.displayed, pending);
        self.retire(&mut frames, [old, None])
    }

    pub(super) fn counts(&self) -> (u64, u64, u64) {
        let frames = self.frames.borrow();
        (frames.imported, frames.dma_imports, frames.uploads)
    }

    pub(super) fn close(self: &Rc<Self>) -> Result<(), StreamError> {
        let mut frames = self.frames.borrow_mut();
        let buffers = [frames.displayed.take(), frames.pending.take()];
        self.retire(&mut frames, buffers)
    }

    fn retire(
        self: &Rc<Self>,
        frames: &mut Frames,
        buffers: [Option<Buffer>; 2],
    ) -> Result<(), StreamError> {
        if buffers.iter().any(Option::is_some) {
            let fence = self.context.fence()?;
            frames.retired.push(Retired {
                buffers,
                fence,
                since: Instant::now(),
            });
        }
        self.poll_fences(frames);
        Ok(())
    }

    fn poll_fences(self: &Rc<Self>, frames: &mut Frames) {
        if frames.retired.is_empty() || self.fence_polling.replace(true) {
            return;
        }
        let session = self.clone();
        glib::timeout_add_local_full(
            Duration::from_millis(2),
            glib::Priority::DEFAULT_IDLE,
            move || {
                const FENCE_TIMEOUT: Duration = Duration::from_secs(2);
                let mut frames = session.frames.borrow_mut();
                let mut failure = None;
                frames
                    .retired
                    .retain(|retired| match retired.fence.ready() {
                        Ok(false) if retired.since.elapsed() < FENCE_TIMEOUT => true,
                        Ok(true) => {
                            for buffer in retired.buffers.into_iter().flatten() {
                                buffer.release(&session.stream);
                            }
                            false
                        }
                        Ok(false) => {
                            failure = Some(StreamError::FenceTimeout);
                            false
                        }
                        Err(error) => {
                            failure = Some(error.into());
                            false
                        }
                    });
                if let Some(error) = failure {
                    glib::g_warning!("dp2-preview", "GPU fence failed: {error}");
                    frames.error = Some(error);
                }
                if frames.retired.is_empty() {
                    session.fence_polling.set(false);
                    glib::ControlFlow::Break
                } else {
                    glib::ControlFlow::Continue
                }
            },
        );
    }
}

fn negotiate(
    stream: &pw::stream::Stream,
    param: Option<&Pod>,
    size: Rectangle,
    dma_buf: bool,
) -> Result<Option<Negotiated>, StreamError> {
    let Some(param) = param else {
        return Ok(None);
    };
    let negotiated = Negotiated::parse(param)?;
    if (negotiated.dma_buf && !dma_buf)
        || Some(size.width) != u32::try_from(negotiated.format.width).ok()
        || Some(size.height) != u32::try_from(negotiated.format.height).ok()
    {
        return Err(StreamError::Format);
    }
    let bytes = negotiated.buffers()?;
    let pod = Pod::from_bytes(&bytes).ok_or(StreamError::Parameters)?;
    stream.update_params(&mut [pod])?;
    Ok(Some(negotiated))
}

#[expect(
    unsafe_code,
    reason = "GLib dispatches the PipeWire loop's Unix file descriptor"
)]
fn watch_fd<F: Fn(bool) -> glib::ControlFlow + 'static>(fd: RawFd, callback: F) -> glib::SourceId {
    /// # Safety
    /// `GLib` must pass the live callback allocation created by `watch_fd`.
    unsafe extern "C" fn dispatch<F: Fn(bool) -> glib::ControlFlow>(
        _fd: i32,
        condition: bindings::GIOCondition,
        data: *mut c_void,
    ) -> i32 {
        // SAFETY: GLib keeps this boxed callback alive until dispatch returns.
        let callback = unsafe { &*data.cast::<F>() };
        let disconnected =
            condition & (bindings::G_IO_ERR | bindings::G_IO_HUP | bindings::G_IO_NVAL) != 0;
        i32::from(callback(disconnected).is_continue())
    }

    /// # Safety
    /// `GLib` must pass the callback allocation exactly once after dispatch
    /// ends.
    unsafe extern "C" fn destroy<F>(data: *mut c_void) {
        // SAFETY: GLib calls this once when it releases the source's callback.
        drop(unsafe { Box::from_raw(data.cast::<F>()) });
    }

    // SAFETY: The Shell uses the default GLib context on this thread.
    // The Session owns the fd until the source is removed.
    unsafe {
        from_glib(bindings::g_unix_fd_add_full(
            glib::Priority::DEFAULT_IDLE.into_glib(),
            fd,
            bindings::G_IO_IN | bindings::G_IO_ERR | bindings::G_IO_HUP | bindings::G_IO_NVAL,
            Some(dispatch::<F>),
            Box::into_raw(Box::new(callback)).cast(),
            Some(destroy::<F>),
        ))
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;
    use rustix::fs::{MemfdFlags, fcntl_add_seals, ftruncate, memfd_create};
    use spa::{param::video::VideoFormat, pod::deserialize::PodDeserializer};

    use super::*;

    #[rstest]
    #[case::complete(20, true, true)]
    #[case::short(19, true, false)]
    #[case::unsealed(20, false, false)]
    fn checks_the_backing_memfd_before_upload(
        #[case] length: u64,
        #[case] sealed: bool,
        #[case] accepted: bool,
    ) -> Result<(), StreamError> {
        let fd = memfd_create("dp2-shell-module-review-test", MemfdFlags::ALLOW_SEALING)?;
        ftruncate(&fd, length)?;
        if sealed {
            fcntl_add_seals(&fd, SealFlags::SHRINK)?;
        }
        let descriptor = Descriptor {
            fd: fd.as_raw_fd(),
            map_offset: 4,
            plane: Plane {
                offset: 8,
                stride: 8,
                end: 16,
            },
        };

        let result = descriptor.checked_fd(false);
        if accepted {
            assert_eq!(result?.as_raw_fd(), fd.as_raw_fd());
        } else {
            assert_matches!(result, Err(StreamError::Buffer));
        }
        Ok(())
    }

    #[test]
    fn removing_the_displayed_buffer_ends_the_stream() {
        let displayed = Buffer(std::ptr::without_provenance_mut(1));
        let pending = Buffer(std::ptr::without_provenance_mut(2));
        let mut frames = Frames {
            pending: Some(pending),
            displayed: Some(displayed),
            ..Frames::default()
        };

        frames.remove(displayed);

        assert_eq!((frames.pending, frames.displayed), (Some(pending), None));
        assert_matches!(frames.error, Some(StreamError::Disconnected));
    }

    #[rstest]
    #[case::memfd(false, 1 << spa::sys::SPA_DATA_MemFd)]
    #[case::dma_buf(true, 1 << spa::sys::SPA_DATA_DmaBuf)]
    fn offers_buffer_data_types_as_flags(
        #[case] dma_buf: bool,
        #[case] data_types: i32,
    ) -> Result<(), StreamError> {
        let format = Format::new(640, 480, VideoFormat::RGBA).expect("a valid preview format");
        let bytes = Negotiated { format, dma_buf }.buffers()?;
        let (_, pod) = PodDeserializer::deserialize_any_from(&bytes).expect("a valid buffer pod");

        assert_eq!(
            pod,
            Value::Object(spa::pod::object!(
                SpaTypes::ObjectParamBuffers,
                ParamType::Buffers,
                Property::new(spa::sys::SPA_PARAM_BUFFERS_blocks, Value::Int(1)),
                Property::new(
                    spa::sys::SPA_PARAM_BUFFERS_dataType,
                    Value::Choice(ChoiceValue::Int(Choice(
                        ChoiceFlags::empty(),
                        ChoiceEnum::Flags {
                            default: data_types,
                            flags: Vec::new()
                        },
                    ))),
                ),
            ))
        );
        Ok(())
    }
}
