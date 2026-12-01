// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{ptr, rc::Rc};

use glib::{
    prelude::*,
    subclass::prelude::*,
    translate::{IntoGlib, IntoGlibPtr, Ptr, from_glib_none},
};

use super::{
    bindings,
    pipewire::{Session, StreamError, Update},
    texture::{Context, Texture},
};

mod imp {
    use std::{cell::RefCell, sync::LazyLock};

    use glib::{
        prelude::*,
        subclass::{Signal, prelude::*},
    };

    use super::{Rc, Session, Texture};

    #[derive(Default)]
    pub struct PreviewStream {
        pub(super) texture: RefCell<Option<Texture>>,
        pub(super) session: RefCell<Option<Rc<Session>>>,
        pub(super) source: RefCell<Option<glib::SourceId>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for PreviewStream {
        const NAME: &'static str = "Dp2PreviewStream";
        type Type = super::PreviewStream;
    }

    impl ObjectImpl for PreviewStream {
        fn properties() -> &'static [glib::ParamSpec] {
            static PROPERTIES: LazyLock<[glib::ParamSpec; 4]> = LazyLock::new(|| {
                [
                    glib::ParamSpecObject::builder::<Texture>("texture")
                        .read_only()
                        .build(),
                    glib::ParamSpecUInt64::builder("dma-frames")
                        .read_only()
                        .build(),
                    glib::ParamSpecUInt64::builder("dma-imports")
                        .read_only()
                        .build(),
                    glib::ParamSpecUInt64::builder("memfd-uploads")
                        .read_only()
                        .build(),
                ]
            });
            &*PROPERTIES
        }

        fn property(&self, _id: usize, spec: &glib::ParamSpec) -> glib::Value {
            let (frames, imports, uploads) = self
                .session
                .borrow()
                .as_ref()
                .map_or((0, 0, 0), |session| session.counts());
            match spec.name() {
                "texture" => self.texture.borrow().to_value(),
                "dma-frames" => frames.to_value(),
                "dma-imports" => imports.to_value(),
                "memfd-uploads" => uploads.to_value(),
                _ => glib::Value::from_type(spec.value_type()),
            }
        }

        fn signals() -> &'static [Signal] {
            static SIGNALS: LazyLock<[Signal; 2]> = LazyLock::new(|| {
                [
                    Signal::builder("frame-ready").build(),
                    Signal::builder("failed")
                        .param_types([String::static_type()])
                        .build(),
                ]
            });
            &*SIGNALS
        }

        fn dispose(&self) {
            self.obj().close();
        }
    }
}

glib::wrapper! {
    /// Receives a dp2 preview on the Shell's `GLib` main context.
    pub struct PreviewStream(ObjectSubclass<imp::PreviewStream>);
}

impl PreviewStream {
    fn open(
        serial: u64,
        width: u32,
        height: u32,
        context: glib::Object,
    ) -> Result<Self, StreamError> {
        let context = Context::new(context)?;
        let session = Session::new(serial, width, height, context)?;
        let obj: Self = glib::Object::new();
        let weak = obj.downgrade();
        let source = session.watch(move |disconnected| {
            let Some(obj) = weak.upgrade() else {
                return glib::ControlFlow::Break;
            };
            if disconnected {
                obj.fail(&StreamError::Disconnected);
                return glib::ControlFlow::Break;
            }
            obj.dispatch()
        });
        obj.imp().session.replace(Some(session));
        obj.imp().source.replace(Some(source));
        Ok(obj)
    }

    fn dispatch(&self) -> glib::ControlFlow {
        let Some(session) = self.imp().session.borrow().clone() else {
            return glib::ControlFlow::Break;
        };
        let result = session.dispatch().and_then(|update| {
            match update {
                Update::Unchanged => return Ok(()),
                Update::Frame(texture) => self.set_texture(Some(texture)),
            }
            if self.imp().session.borrow().is_some() {
                session.swapped()?;
            }
            Ok(())
        });
        if let Err(error) = result {
            self.fail(&error);
            return glib::ControlFlow::Break;
        }
        if self.imp().session.borrow().is_none() {
            return glib::ControlFlow::Break;
        }
        glib::ControlFlow::Continue
    }

    fn fail(&self, error: &StreamError) {
        self.set_texture(None);
        self.close();
        self.emit_by_name::<()>("failed", &[&error.to_string()]);
    }

    fn set_texture(&self, texture: Option<Texture>) {
        let changed = self.imp().texture.borrow().as_ref() != texture.as_ref();
        self.imp().texture.replace(texture);
        if changed {
            self.notify("texture");
        }
        self.emit_by_name::<()>("frame-ready", &[]);
    }

    fn close(&self) {
        if let Some(source) = self.imp().source.take()
            && let Some(source) = glib::MainContext::default().find_source_by_id(&source)
        {
            source.destroy();
        }
        self.imp().texture.take();
        if let Some(session) = self.imp().session.take() {
            let (frames, imports, uploads) = session.counts();
            glib::g_message!(
                "dp2-preview",
                "Preview closed: {frames} DMA-BUF frames, {imports} EGL imports, {uploads} memfd uploads"
            );
            if let Err(error) = session.close() {
                glib::g_warning!(
                    "dp2-preview",
                    "Could not retire the preview texture: {error}"
                );
            }
        }
    }
}

#[expect(
    unsafe_code,
    reason = "the typelib resolves this GObject type function by symbol"
)]
#[unsafe(no_mangle)]
extern "C" fn dp2_preview_stream_get_type() -> glib::ffi::GType {
    PreviewStream::static_type().into_glib()
}

/// # Safety
/// Call on the Shell's main context. A non-null `context` must be a live
/// `CoglContext`. A non-null `error` must point to a null `GError` pointer.
#[expect(unsafe_code, reason = "GJS calls the constructor through the typelib")]
#[unsafe(no_mangle)]
unsafe extern "C" fn dp2_preview_stream_new(
    serial: u64,
    width: u32,
    height: u32,
    context: *mut bindings::CoglContext,
    error: *mut *mut glib::ffi::GError,
) -> *mut glib::gobject_ffi::GObject {
    if context.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: The C constructor requires a live CoglContext, which derives from
    // GObject.
    let context = unsafe { from_glib_none(context.cast::<glib::gobject_ffi::GObject>()) };
    match PreviewStream::open(serial, width, height, context) {
        Ok(preview) => preview.upcast::<glib::Object>().into_glib_ptr(),
        Err(problem) => {
            if !error.is_null() {
                // SAFETY: The caller passes a GError out parameter or null.
                unsafe {
                    *error = glib::Error::new(glib::FileError::Failed, &problem.to_string())
                        .into_glib_ptr();
                };
            }
            ptr::null_mut()
        }
    }
}

/// # Safety
/// Call on the Shell's main context after detaching the texture from its actor.
/// A non-null `preview` must be a live `Dp2PreviewStream`.
#[expect(unsafe_code, reason = "GJS closes the stream through the typelib")]
#[unsafe(no_mangle)]
unsafe extern "C" fn dp2_preview_stream_close(preview: *mut glib::gobject_ffi::GObject) {
    if !preview.is_null() {
        // SAFETY: GObject introspection passes a live Dp2PreviewStream as the
        // receiver.
        let object: glib::Object = unsafe { from_glib_none(preview) };
        if let Ok(preview) = object.downcast::<PreviewStream>() {
            preview.close();
        }
    }
}
