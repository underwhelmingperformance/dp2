// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::RefCell;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use dp2_varlink::{PreviewFrameInfo, PreviewStreamInfo};
use gstreamer::{self as gst, prelude::*};
use gtk::{
    gdk, glib,
    prelude::{BoxExt as _, WidgetExt as _},
};
use tracing::warn;

use super::i18n::gettext;

/// A live preview: the newest frame, or a title and an explanation while
/// there is no frame.
pub(crate) struct PreviewView {
    pub(crate) root: gtk::Stack,
    picture: gtk::Picture,
    placeholder: adw::StatusPage,
    /// A spinner and a label over the picture.
    loading: gtk::Box,
    stream: RefCell<Option<PreviewPipeline>>,
}

impl PreviewView {
    pub(crate) fn new() -> Self {
        let picture = gtk::Picture::builder()
            .content_fit(gtk::ContentFit::Contain)
            .can_shrink(true)
            .build();
        let placeholder = adw::StatusPage::builder()
            .icon_name("camera-web-symbolic")
            .css_classes(["compact"])
            .build();
        let loading = gtk::Box::builder()
            .orientation(gtk::Orientation::Horizontal)
            .spacing(6)
            .halign(gtk::Align::Center)
            .valign(gtk::Align::End)
            .margin_bottom(12)
            .css_classes(["osd", "toolbar"])
            .visible(false)
            .build();
        loading.append(&adw::Spinner::new());
        loading.append(&gtk::Label::new(Some(&gettext("Preparing depth model"))));
        let frame = gtk::Overlay::builder().child(&picture).build();
        frame.add_overlay(&loading);
        let root = gtk::Stack::builder()
            .height_request(240)
            .css_classes(["card"])
            .overflow(gtk::Overflow::Hidden)
            .build();
        root.add_named(&frame, Some("frame"));
        root.add_named(&placeholder, Some("placeholder"));
        root.set_visible_child(&placeholder);
        Self {
            root,
            picture,
            placeholder,
            loading,
            stream: RefCell::default(),
        }
    }

    /// Shows a spinner over the picture while the effect's model loads.
    pub(crate) fn set_loading(&self, loading: bool) {
        self.loading.set_visible(loading);
    }

    pub(crate) fn show_stream(
        &self,
        info: PreviewStreamInfo,
        on_failure: impl Fn() + 'static,
    ) -> Result<(), PreviewPipelineError> {
        let (pipeline, paintable) = PreviewPipeline::open(info, on_failure)?;
        self.picture.set_paintable(Some(&paintable));
        self.root.set_visible_child_name("frame");
        self.stream.replace(Some(pipeline));
        Ok(())
    }

    pub(crate) fn stop_stream(&self) {
        if let Some(pipeline) = self.stream.take() {
            self.picture.set_paintable(None::<&gdk::Paintable>);
            self.root.set_visible_child(&self.placeholder);
            drop(pipeline);
        }
    }

    /// Shows `frame`.
    pub(crate) fn show_frame(&self, frame: &PreviewFrameInfo) {
        self.stop_stream();
        let Some(texture) = texture(frame) else {
            warn!(
                sequence = frame.sequence,
                "the preview frame could not be decoded"
            );
            return;
        };
        self.picture.set_paintable(Some(&texture));
        self.root.set_visible_child_name("frame");
    }

    /// Shows `title` and `description` in place of a frame.
    pub(crate) fn show_placeholder(&self, title: &str, description: &str) {
        self.placeholder.set_title(title);
        self.placeholder.set_description(Some(description));
        if self.stream.borrow().is_some() {
            return;
        }
        self.picture.set_paintable(None::<&gdk::Paintable>);
        self.root.set_visible_child(&self.placeholder);
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum PreviewPipelineError {
    #[error(transparent)]
    GStreamer(#[from] glib::Error),
    #[error(transparent)]
    Setup(#[from] glib::BoolError),
    #[error(transparent)]
    State(#[from] gst::StateChangeError),
    #[error("the preview pipeline has no message bus")]
    NoBus,
    #[error("the preview sink did not provide a paintable")]
    NoPaintable,
}

struct PreviewPipeline {
    pipeline: gst::Pipeline,
    _bus_watch: gst::bus::BusWatchGuard,
}

impl PreviewPipeline {
    fn open(
        info: PreviewStreamInfo,
        on_failure: impl Fn() + 'static,
    ) -> Result<(Self, gdk::Paintable), PreviewPipelineError> {
        gst::init()?;
        let serial = info.serial;
        let properties = gst::Structure::builder("preview")
            .field("media.type", "Video")
            .field("media.category", "Capture")
            .field("media.role", "Production")
            .field("node.name", "dp2-preview-stream-settings")
            .field("node.dont-fallback", "true")
            .build();
        let source = gst::ElementFactory::make("pipewiresrc")
            .property("target-object", serial.to_string())
            .property("client-name", "dp2-preview-stream-settings")
            .property("stream-properties", properties)
            .build()?;
        let sink = gst::ElementFactory::make("gtk4paintablesink")
            .property("sync", false)
            .build()?;
        let paintable = sink
            .property::<Option<gdk::Paintable>>("paintable")
            .ok_or(PreviewPipelineError::NoPaintable)?;
        let pipeline = gst::Pipeline::new();
        pipeline.add_many([&source, &sink])?;
        source.link(&sink)?;
        let bus = pipeline.bus().ok_or(PreviewPipelineError::NoBus)?;
        let bus_watch = bus.add_watch_local(move |_, message| {
            if let gst::MessageView::Error(error) = message.view() {
                warn!(%serial, error = %error.error(), debug = ?error.debug(), "opening the preview stream failed, using bytes");
                on_failure();
                return glib::ControlFlow::Break;
            }
            glib::ControlFlow::Continue
        })?;
        let preview = Self {
            pipeline,
            _bus_watch: bus_watch,
        };
        preview.pipeline.set_state(gst::State::Playing)?;
        Ok((preview, paintable))
    }
}

impl Drop for PreviewPipeline {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

/// Decodes the RGBA8 pixels of `frame` into a texture.
fn texture(frame: &PreviewFrameInfo) -> Option<gdk::MemoryTexture> {
    let pixels = BASE64_STANDARD.decode(&frame.rgba_base64).ok()?;
    let width = i32::try_from(frame.width).ok()?;
    let height = i32::try_from(frame.height).ok()?;
    let stride = usize::try_from(frame.width).ok()?.checked_mul(4)?;
    if pixels.len() < stride.checked_mul(usize::try_from(frame.height).ok()?)? {
        return None;
    }
    Some(gdk::MemoryTexture::new(
        width,
        height,
        gdk::MemoryFormat::R8g8b8a8,
        &glib::Bytes::from_owned(pixels),
        stride,
    ))
}
