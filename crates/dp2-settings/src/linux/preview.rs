// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use base64::{Engine as _, prelude::BASE64_STANDARD};
use dp2_varlink::PreviewFrameInfo;
use gtk::{gdk, glib};
use tracing::warn;

/// A live preview: the newest frame, or a title and an explanation while
/// there is no frame.
pub(crate) struct PreviewView {
    pub(crate) root: gtk::Stack,
    picture: gtk::Picture,
    placeholder: adw::StatusPage,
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
        let root = gtk::Stack::builder()
            .height_request(240)
            .css_classes(["card"])
            .overflow(gtk::Overflow::Hidden)
            .build();
        root.add_named(&picture, Some("frame"));
        root.add_named(&placeholder, Some("placeholder"));
        root.set_visible_child(&placeholder);
        Self {
            root,
            picture,
            placeholder,
        }
    }

    /// Shows `frame`.
    pub(crate) fn show_frame(&self, frame: &PreviewFrameInfo) {
        let Some(texture) = texture(frame) else {
            warn!(
                sequence = frame.sequence,
                "the preview frame could not be decoded"
            );
            return;
        };
        self.picture.set_paintable(Some(&texture));
        self.root.set_visible_child(&self.picture);
    }

    /// Shows `title` and `description` in place of a frame.
    pub(crate) fn show_placeholder(&self, title: &str, description: &str) {
        self.placeholder.set_title(title);
        self.placeholder.set_description(Some(description));
        self.picture.set_paintable(None::<&gdk::Paintable>);
        self.root.set_visible_child(&self.placeholder);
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
