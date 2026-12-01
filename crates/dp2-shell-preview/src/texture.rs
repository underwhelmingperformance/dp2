// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{ffi::c_void, os::fd::RawFd, ptr};

#[cfg(cogl_renderer_egl)]
use glib::translate::from_glib_none;
use glib::{
    prelude::*,
    translate::{FromGlib, FromGlibPtrFull, Ptr, from_glib_full},
};
use khronos_egl as egl;
use pipewire::spa::param::video::VideoFormat;

use super::{bindings as cogl, layout::Plane};

glib::wrapper! {
    pub(super) struct Texture(Object<cogl::CoglTexture>);

    match fn {
        type_ => || cogl::cogl_texture_get_type(),
    }
}

const EGL: egl::Instance<egl::Static> = egl::Instance::new(egl::Static);
const LINUX_DMA_BUF_EXT: egl::Enum = 0x3270;
const LINUX_DRM_FOURCC_EXT: egl::Attrib = 0x3271;
const DMA_BUF_PLANE0_FD_EXT: egl::Attrib = 0x3272;
const DMA_BUF_PLANE0_OFFSET_EXT: egl::Attrib = 0x3273;
const DMA_BUF_PLANE0_PITCH_EXT: egl::Attrib = 0x3274;
const DMA_BUF_PLANE0_MODIFIER_LO_EXT: egl::Attrib = 0x3443;
const DMA_BUF_PLANE0_MODIFIER_HI_EXT: egl::Attrib = 0x3444;

#[derive(Debug, thiserror::Error)]
pub(super) enum TextureError {
    #[error("the Shell's EGL context is unavailable")]
    Context,
    #[error("EGL rejected the preview operation: {0}")]
    Egl(#[from] egl::Error),
    #[error("Cogl rejected the preview texture: {0}")]
    Cogl(#[from] glib::Error),
    #[error("the preview plane exceeds Cogl's limits")]
    Layout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Format {
    pub(super) width: i32,
    pub(super) height: i32,
    pub(super) layout: VideoFormat,
}

impl Format {
    const MAX_DIMENSION: u32 = 4096;

    pub(super) const LAYOUTS: [VideoFormat; 4] = [
        VideoFormat::RGBA,
        VideoFormat::BGRA,
        VideoFormat::RGB,
        VideoFormat::BGR,
    ];

    pub(super) fn new(width: u32, height: u32, layout: VideoFormat) -> Option<Self> {
        if !Self::dimensions_supported(width, height) || !Self::LAYOUTS.contains(&layout) {
            return None;
        }
        Some(Self {
            width: i32::try_from(width).ok()?,
            height: i32::try_from(height).ok()?,
            layout,
        })
    }

    pub(super) fn dimensions_supported(width: u32, height: u32) -> bool {
        (1..=Self::MAX_DIMENSION).contains(&width) && (1..=Self::MAX_DIMENSION).contains(&height)
    }

    pub(super) fn row_bytes(self) -> Option<u32> {
        let bytes = if matches!(self.layout, VideoFormat::RGB | VideoFormat::BGR) {
            3
        } else {
            4
        };
        u32::try_from(self.width).ok()?.checked_mul(bytes)
    }

    fn drm_fourcc(self) -> egl::Attrib {
        let fourcc = match self.layout {
            VideoFormat::BGRA => *b"AR24",
            VideoFormat::RGB => *b"BG24",
            VideoFormat::BGR => *b"RG24",
            _ => *b"AB24",
        };
        u32::from_le_bytes(fourcc) as egl::Attrib
    }

    fn cogl(self) -> cogl::CoglPixelFormat {
        match self.layout {
            VideoFormat::BGRA => cogl::COGL_PIXEL_FORMAT_BGRA_8888_PRE,
            VideoFormat::RGB => cogl::COGL_PIXEL_FORMAT_RGB_888,
            VideoFormat::BGR => cogl::COGL_PIXEL_FORMAT_BGR_888,
            _ => cogl::COGL_PIXEL_FORMAT_RGBA_8888_PRE,
        }
    }
}

pub(super) struct Context {
    object: glib::Object,
    display: Option<egl::Display>,
    current: Option<egl::Context>,
}

impl Context {
    #[expect(unsafe_code, reason = "Cogl exposes its EGL display through its C API")]
    pub(super) fn new(object: glib::Object) -> Result<Self, TextureError> {
        // SAFETY: Cogl initialises this GType in the calling Shell process.
        let context_type = unsafe { glib::Type::from_glib(cogl::cogl_context_get_type()) };
        if !object.type_().is_a(context_type) {
            return Err(TextureError::Context);
        }
        let raw = object.as_ptr().cast();
        // SAFETY: The GType check confirms that the object is a live
        // CoglContext.
        let display = unsafe { display_for(raw) };
        let display = if display.is_null() {
            None
        } else {
            // SAFETY: Cogl owns this display for the lifetime of the context.
            Some(unsafe { egl::Display::from_ptr(display) })
        };
        let current = if display == EGL.get_current_display() {
            EGL.get_current_context()
        } else {
            None
        };
        Ok(Self {
            object,
            display,
            current,
        })
    }

    fn raw(&self) -> *mut cogl::CoglContext {
        self.object.as_ptr().cast()
    }

    pub(super) fn supports_dma_buf(&self) -> bool {
        self.current.is_some()
            && self.display.is_some_and(|display| {
                EGL.query_string(Some(display), egl::EXTENSIONS)
                    .is_ok_and(|extensions| {
                        extensions
                            .to_bytes()
                            .split(|b| *b == b' ')
                            .any(|extension| extension == b"EGL_EXT_image_dma_buf_import_modifiers")
                    })
            })
    }

    #[expect(unsafe_code, reason = "Cogl wraps an EGL image as a GObject texture")]
    pub(super) fn import(
        &self,
        format: Format,
        plane: Plane,
        fd: RawFd,
        map_offset: u32,
    ) -> Result<Texture, TextureError> {
        let display = self.current_display()?;
        let offset = map_offset
            .checked_add(plane.offset)
            .ok_or(TextureError::Layout)?;
        if offset > i32::MAX.cast_unsigned() {
            return Err(TextureError::Layout);
        }
        let fd = egl::Attrib::try_from(fd).or(Err(TextureError::Layout))?;
        let width = egl::Attrib::try_from(format.width).or(Err(TextureError::Layout))?;
        let height = egl::Attrib::try_from(format.height).or(Err(TextureError::Layout))?;
        let image = EGL.create_image(
            display,
            // SAFETY: The DMA-BUF import extension requires EGL_NO_CONTEXT and
            // a null buffer.
            unsafe { egl::Context::from_ptr(ptr::null_mut()) },
            LINUX_DMA_BUF_EXT,
            // SAFETY: EGL reads the DMA-BUF descriptor from the attribute list.
            unsafe { egl::ClientBuffer::from_ptr(ptr::null_mut()) },
            &[
                egl::WIDTH as egl::Attrib,
                width,
                egl::HEIGHT as egl::Attrib,
                height,
                LINUX_DRM_FOURCC_EXT,
                format.drm_fourcc(),
                DMA_BUF_PLANE0_FD_EXT,
                fd,
                DMA_BUF_PLANE0_OFFSET_EXT,
                offset as egl::Attrib,
                DMA_BUF_PLANE0_PITCH_EXT,
                plane.stride as egl::Attrib,
                DMA_BUF_PLANE0_MODIFIER_LO_EXT,
                0,
                DMA_BUF_PLANE0_MODIFIER_HI_EXT,
                0,
                egl::ATTRIB_NONE,
            ],
        )?;
        let mut error = ptr::null_mut();
        // SAFETY: The image belongs to the current Cogl context's EGL display.
        let texture = unsafe {
            cogl::cogl_texture_2d_new_from_egl_image(
                self.raw(),
                format.width,
                format.height,
                format.cogl(),
                image.as_ptr(),
                cogl::COGL_EGL_IMAGE_FLAG_NONE,
                &raw mut error,
            )
        };
        let destroyed = EGL.destroy_image(display, image);
        // SAFETY: Cogl returns a new reference on success and a GError on
        // failure.
        let texture = unsafe { new_texture(texture, error) }?;
        destroyed?;
        Ok(texture)
    }

    #[expect(
        unsafe_code,
        reason = "Cogl allocates a GObject texture through its C API"
    )]
    pub(super) fn allocate(&self, format: Format) -> Result<Texture, TextureError> {
        // SAFETY: The context is live, and Format checked the texture
        // dimensions.
        let texture =
            unsafe { cogl::cogl_texture_2d_new_with_size(self.raw(), format.width, format.height) };
        // SAFETY: Cogl returns a new reference to the texture.
        unsafe { new_texture(texture, ptr::null_mut()) }
    }

    fn current_display(&self) -> Result<egl::Display, TextureError> {
        self.display
            .filter(|display| Some(*display) == EGL.get_current_display())
            .filter(|_| self.current.is_some() && self.current == EGL.get_current_context())
            .ok_or(TextureError::Context)
    }

    pub(super) fn check_current(&self) -> Result<(), TextureError> {
        self.current_display()?;
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "Cogl journals draws and EGL fences their execution"
    )]
    pub(super) fn fence(&self) -> Result<Fence, TextureError> {
        let display = self.current_display()?;
        // SAFETY: The Shell's Cogl context is current and owns this display.
        unsafe { cogl::cogl_context_flush(self.raw()) };
        // SAFETY: This fence uses the current context and no external handles.
        let sync = unsafe {
            EGL.create_sync(
                display,
                egl::SYNC_FENCE.cast_unsigned(),
                &[egl::ATTRIB_NONE],
            )
        }?;
        let fence = Fence { display, sync };
        fence.poll(egl::SYNC_FLUSH_COMMANDS_BIT)?;
        Ok(fence)
    }
}

/// # Safety
/// `context` must point to a live `CoglContext`.
#[cfg(not(cogl_renderer_egl))]
#[expect(unsafe_code, reason = "Cogl exposes the EGL display through its C API")]
unsafe fn display_for(context: *mut cogl::CoglContext) -> *mut c_void {
    // SAFETY: The caller provides a live CoglContext.
    unsafe { cogl::cogl_context_get_egl_display(context) }
}

#[cfg(cogl_renderer_egl)]
#[expect(
    unsafe_code,
    reason = "Cogl exposes the EGL renderer through its C API"
)]
unsafe fn display_for(context: *mut cogl::CoglContext) -> *mut c_void {
    // SAFETY: The caller provides a live CoglContext with a renderer.
    let renderer = unsafe { cogl::cogl_context_get_renderer(context) };
    // SAFETY: Cogl initialises the EGL renderer's GType in the calling process.
    let egl_type = unsafe { glib::Type::from_glib(cogl::cogl_renderer_egl_get_type()) };
    // SAFETY: The context owns the returned CoglRenderer.
    let object: glib::Object = unsafe { from_glib_none(renderer.cast()) };
    if !object.type_().is_a(egl_type) {
        return ptr::null_mut();
    }
    // SAFETY: The renderer's GType confirms it is a CoglRendererEGL.
    unsafe { cogl::cogl_renderer_egl_get_edisplay(renderer.cast()) }
}

#[expect(
    unsafe_code,
    reason = "Cogl returns owned references from its C constructors"
)]
unsafe fn new_texture(
    texture: *mut cogl::CoglTexture,
    error: *mut cogl::GError,
) -> Result<Texture, TextureError> {
    if !error.is_null() {
        // SAFETY: The caller transfers a GError allocated by Cogl.
        return Err(unsafe { glib::Error::from_glib_full(error.cast()) }.into());
    }
    if texture.is_null() {
        return Err(TextureError::Context);
    }
    // SAFETY: The caller transfers Cogl's full reference to a GObject.
    Ok(unsafe { from_glib_full(texture.cast()) })
}

#[expect(
    unsafe_code,
    reason = "Cogl uploads the mapped shared memory through its C API"
)]
pub(super) fn upload(
    texture: &Texture,
    format: Format,
    stride: u32,
    bytes: &[u8],
) -> Result<(), TextureError> {
    let row_bytes = format.row_bytes().ok_or(TextureError::Layout)?;
    let width = u32::try_from(format.width).or(Err(TextureError::Layout))?;
    let height = u32::try_from(format.height).or(Err(TextureError::Layout))?;
    let signed_stride = i32::try_from(stride).or(Err(TextureError::Layout))?;
    let size = u32::try_from(bytes.len()).or(Err(TextureError::Layout))?;
    if Plane::packed(row_bytes, height, 0, signed_stride, size, size).is_none() {
        return Err(TextureError::Layout);
    }
    // SAFETY: The texture is a CoglTexture and the slice contains the entire
    // declared plane.
    let success = unsafe {
        cogl::cogl_texture_set_region(
            texture.as_ptr(),
            0,
            0,
            0,
            0,
            width,
            height,
            format.width,
            format.height,
            format.cogl(),
            stride,
            bytes.as_ptr(),
        )
    };
    if success == 0 {
        return Err(TextureError::Context);
    }
    Ok(())
}

pub(super) struct Fence {
    display: egl::Display,
    sync: egl::Sync,
}

impl Fence {
    pub(super) fn ready(&self) -> Result<bool, TextureError> {
        self.poll(0)
    }

    #[expect(
        unsafe_code,
        reason = "the buffer must remain dequeued until the GPU finishes reading"
    )]
    fn poll(&self, flags: egl::Int) -> Result<bool, TextureError> {
        // SAFETY: This display created the fence. A zero timeout only polls it.
        let status = unsafe { EGL.client_wait_sync(self.display, self.sync, flags, 0) }?;
        Ok(status == egl::CONDITION_SATISFIED)
    }
}

impl Drop for Fence {
    #[expect(
        unsafe_code,
        reason = "EGL requires the display that created the fence"
    )]
    fn drop(&mut self) {
        // SAFETY: This display created the fence.
        let _ = unsafe { EGL.destroy_sync(self.display, self.sync) };
    }
}
