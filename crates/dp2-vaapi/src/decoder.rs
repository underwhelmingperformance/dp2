// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    os::fd::OwnedFd,
    rc::Rc,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};

use cros_libva::{
    Buffer, BufferType, Config, Context, Display, DrmPrimeSurfaceDescriptor, HuffmanTable,
    HuffmanTableBufferJPEGBaseline, HuffmanTableBufferJPEGBaselineHuffmanTable, IQMatrix,
    IQMatrixBufferJPEGBaseline, Picture, PictureParameter, PictureParameterBufferJPEGBaseline,
    PictureParameterBufferJPEGBaselineComponent, SliceParameter, SliceParameterBufferJPEGBaseline,
    Surface, VA_FOURCC_NV12, VA_FOURCC_YUY2, VA_RT_FORMAT_YUV420, VA_RT_FORMAT_YUV422,
    VA_SLICE_DATA_FLAG_ALL, VAConfigAttrib, VAConfigAttribType, VAEntrypoint, VAProfile,
    VARectangle, VASliceParameterBufferJPEGBaselineComponent,
};
use dp2_core::{DecodedJpeg, Dimensions, HardwareDecodeError, HardwareJpegDecoder, PendingJpeg};
use tracing::{debug, info};

use crate::{
    error::VaapiError,
    jpeg::JpegHeaders,
    layout::{ExportedLayer, ExportedObject, Sampling, SurfaceKey, SurfaceLayout, check_export},
};

/// Decodes baseline JPEG images with VA-API, into surfaces that the GPU
/// importer reads as DMA-BUFs.
///
/// libva's objects cannot move between threads, so a thread of the decoder's
/// own keeps them and decodes each image that [`HardwareJpegDecoder::decode`]
/// sends it. The thread opens the first VA-API device when the first image
/// arrives, so a daemon without a Motion JPEG camera never loads the VA-API
/// driver. The decoder reuses surfaces for images with the same size and
/// subsampling. A decoded image keeps its surface reserved until it drops.
pub struct VaapiJpegDecoder {
    requests: Option<mpsc::Sender<Request>>,
    worker: Option<JoinHandle<()>>,
}

/// An image of the size `dimensions` for the decoder's thread, and where to
/// send the result.
struct Request {
    jpeg: Arc<[u8]>,
    dimensions: Dimensions,
    reply: mpsc::SyncSender<DecodeResult>,
}

type DecodeResult = Result<DecodedJpeg, VaapiError>;

impl VaapiJpegDecoder {
    /// Starts the decoder's thread. The first image that it decodes fails
    /// with [`VaapiError::NoDevice`] when no VA-API device opens, and with
    /// [`VaapiError::NoJpegDecoder`] when the device cannot decode baseline
    /// JPEG. Every later image fails with [`VaapiError::Stopped`].
    ///
    /// # Errors
    ///
    /// Returns [`VaapiError::Io`] when the thread cannot start.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_vaapi::VaapiJpegDecoder;
    ///
    /// let _decoder = VaapiJpegDecoder::new()?;
    /// # Ok::<(), dp2_vaapi::VaapiError>(())
    /// ```
    pub fn new() -> Result<Self, VaapiError> {
        let (requests, received) = mpsc::channel::<Request>();
        let worker = thread::Builder::new()
            .name("dp2-vaapi".to_owned())
            .spawn(move || {
                let mut received = received.into_iter();
                let Some(first) = received.next() else {
                    return;
                };
                let mut worker = match Worker::open() {
                    Ok(worker) => worker,
                    Err(err) => {
                        let _ = first.reply.send(Err(err));
                        return;
                    }
                };
                for request in std::iter::once(first).chain(received) {
                    let decoded = worker.decode(&request.jpeg, request.dimensions);
                    let _ = request.reply.send(decoded);
                }
            })?;
        Ok(Self {
            requests: Some(requests),
            worker: Some(worker),
        })
    }

    fn request(
        &self,
        jpeg: Arc<[u8]>,
        dimensions: Dimensions,
    ) -> Result<mpsc::Receiver<DecodeResult>, VaapiError> {
        let (reply, result) = mpsc::sync_channel(1);
        let request = Request {
            jpeg,
            dimensions,
            reply,
        };
        self.requests
            .as_ref()
            .and_then(|requests| requests.send(request).ok())
            .ok_or(VaapiError::Stopped)?;
        Ok(result)
    }
}

impl HardwareJpegDecoder for VaapiJpegDecoder {
    fn decode(
        &self,
        jpeg: &[u8],
        dimensions: Dimensions,
    ) -> Result<DecodedJpeg, HardwareDecodeError> {
        let result = self.request(Arc::from(jpeg), dimensions)?;
        Ok(result.recv().unwrap_or(Err(VaapiError::Stopped))?)
    }

    fn submit(self: Arc<Self>, jpeg: Arc<[u8]>, dimensions: Dimensions) -> PendingJpeg {
        let result = self.request(jpeg, dimensions);
        Box::new(move || Ok(result?.recv().unwrap_or(Err(VaapiError::Stopped))?))
    }
}

impl Drop for VaapiJpegDecoder {
    fn drop(&mut self) {
        // The thread stops when its channel closes.
        self.requests = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The decoder's thread's state.
struct Worker {
    // The sessions drop before the display that they use.
    sessions: Vec<Session>,
    display: Rc<Display>,
}

/// A decoding context and its surface for images of one size and
/// subsampling.
struct Session {
    key: SurfaceKey,
    // Fields drop in this order: the context before the surface and the
    // configuration that it uses.
    context: Rc<Context>,
    surface: Surface<()>,
    _config: Config,
    /// The surface's memory, exported once.
    exported: Arc<OwnedFd>,
    layout: SurfaceLayout,
}

impl Worker {
    fn open() -> Result<Self, VaapiError> {
        let display = Display::open().ok_or(VaapiError::NoDevice)?;
        let profile = VAProfile::VAProfileJPEGBaseline;
        let decodes_jpeg = display.query_config_profiles()?.contains(&profile)
            && display
                .query_config_entrypoints(profile)?
                .contains(&VAEntrypoint::VAEntrypointVLD);
        if !decodes_jpeg {
            return Err(VaapiError::NoJpegDecoder);
        }
        let vendor = display.query_vendor_string();
        info!(?vendor, "decoding Motion JPEG with VA-API");
        Ok(Self {
            sessions: Vec::new(),
            display,
        })
    }

    fn decode(&mut self, jpeg: &[u8], dimensions: Dimensions) -> Result<DecodedJpeg, VaapiError> {
        let headers = JpegHeaders::parse(jpeg)?;
        let key = SurfaceKey::new(&headers.frame, dimensions)?;
        self.sessions
            .retain(|session| session.key == key || !session.available());
        let available = self
            .sessions
            .iter()
            .position(|session| session.key == key && session.available());
        let session = if let Some(index) = available {
            &self.sessions[index]
        } else {
            self.sessions.push_mut(Session::new(&self.display, key)?)
        };

        let mut picture = Picture::new(0, Rc::clone(&session.context), &session.surface);
        for buffer in buffers(&session.context, &headers, jpeg)? {
            picture.add_buffer(buffer);
        }
        if let Err((err, _)) = picture.begin()?.render()?.end()?.sync() {
            return Err(err.into());
        }

        Ok(DecodedJpeg::from_shared_dma_buf(
            Arc::clone(&session.exported),
            key.sampling.capture_format(),
            key.dimensions,
            session.layout.stride,
            session.layout.len,
        ))
    }
}

impl Session {
    fn available(&self) -> bool {
        Arc::strong_count(&self.exported) == 1
    }

    fn new(display: &Rc<Display>, key: SurfaceKey) -> Result<Self, VaapiError> {
        let (rt_format, fourcc) = match key.sampling {
            Sampling::Yuv422 => (VA_RT_FORMAT_YUV422, VA_FOURCC_YUY2),
            Sampling::Yuv420 => (VA_RT_FORMAT_YUV420, VA_FOURCC_NV12),
        };
        let (width, height) = (key.dimensions.width(), key.dimensions.height());
        let config = display.create_config(
            vec![VAConfigAttrib {
                type_: VAConfigAttribType::VAConfigAttribRTFormat,
                value: rt_format,
            }],
            VAProfile::VAProfileJPEGBaseline,
            VAEntrypoint::VAEntrypointVLD,
        )?;
        let surface = display
            .create_surfaces(rt_format, Some(fourcc), width, height, None, vec![()])?
            .pop()
            .ok_or(VaapiError::Stopped)?;
        let context = display.create_context::<()>(&config, width, height, None, true)?;
        let (exported, layout) = export(&surface, key.sampling, width, height)?;
        debug!(?key, ?layout, "created a VA-API surface");
        Ok(Self {
            key,
            context,
            surface,
            _config: config,
            exported: Arc::new(exported),
            layout,
        })
    }
}

/// Exports `surface` and checks that the importer can read it.
fn export(
    surface: &Surface<()>,
    sampling: Sampling,
    width: u32,
    height: u32,
) -> Result<(OwnedFd, SurfaceLayout), VaapiError> {
    let DrmPrimeSurfaceDescriptor {
        objects, layers, ..
    } = surface.export_prime()?;
    let described: Vec<ExportedObject> = objects
        .iter()
        .map(|object| ExportedObject {
            size: object.size,
            modifier: object.drm_format_modifier,
        })
        .collect();
    let layers: Vec<ExportedLayer> = layers
        .iter()
        .map(|layer| ExportedLayer {
            drm_format: layer.drm_format,
            planes: layer.num_planes,
            object_index: layer.object_index,
            offset: layer.offset,
            pitch: layer.pitch,
        })
        .collect();
    let layout = check_export(&described, &layers, sampling, width, height)?;
    let fd = objects
        .into_iter()
        .next()
        .map(|object| object.fd)
        .ok_or(VaapiError::Stopped)?;
    Ok((fd, layout))
}

/// The VA-API buffers that describe the image in `jpeg`, whose headers are
/// `headers`.
fn buffers(
    context: &Rc<Context>,
    headers: &JpegHeaders,
    jpeg: &[u8],
) -> Result<Vec<Buffer>, VaapiError> {
    let components = &headers.frame.components;
    let picture_components: [PictureParameterBufferJPEGBaselineComponent; 255] =
        std::array::from_fn(|index| match components.get(index) {
            Some(component) => PictureParameterBufferJPEGBaselineComponent::new(
                component.id,
                component.horizontal_sampling,
                component.vertical_sampling,
                component.quantisation_table,
            ),
            None => PictureParameterBufferJPEGBaselineComponent::new(0, 0, 0, 0),
        });
    let picture = PictureParameterBufferJPEGBaseline::new(
        headers.frame.width,
        headers.frame.height,
        picture_components,
        u8::try_from(components.len()).map_err(|_| VaapiError::TooLarge)?,
        0,
        0,
        VARectangle {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
    );

    let quantisation = IQMatrixBufferJPEGBaseline::new(
        headers.quantisation.map(|table| u8::from(table.is_some())),
        headers.quantisation.map(|table| table.unwrap_or([0; 64])),
    );

    let huffman = HuffmanTableBufferJPEGBaseline::new(
        [1, 1],
        headers.huffman.clone().map(|tables| {
            HuffmanTableBufferJPEGBaselineHuffmanTable::new(
                tables.dc.counts,
                tables.dc.values,
                tables.ac.counts,
                tables.ac.values,
                [0, 0],
            )
        }),
    );

    let scan = &headers.scan;
    let scan_components: [VASliceParameterBufferJPEGBaselineComponent; 4] =
        std::array::from_fn(|index| match scan.components.get(index) {
            Some(component) => VASliceParameterBufferJPEGBaselineComponent::new(
                component.id,
                component.dc_table,
                component.ac_table,
            ),
            None => VASliceParameterBufferJPEGBaselineComponent::new(0, 0, 0),
        });
    let data = jpeg[scan.data.clone()].to_vec();
    let slice = SliceParameterBufferJPEGBaseline::new(
        u32::try_from(data.len()).map_err(|_| VaapiError::TooLarge)?,
        0,
        VA_SLICE_DATA_FLAG_ALL,
        0,
        0,
        scan_components,
        u8::try_from(scan.components.len()).map_err(|_| VaapiError::TooLarge)?,
        headers.restart_interval,
        headers.mcu_count(),
    );

    Ok(vec![
        context.create_buffer(BufferType::PictureParameter(
            PictureParameter::JPEGBaseline(picture),
        ))?,
        context.create_buffer(BufferType::IQMatrix(IQMatrix::JPEGBaseline(quantisation)))?,
        context.create_buffer(BufferType::HuffmanTable(HuffmanTable::JPEGBaseline(
            huffman,
        )))?,
        context.create_buffer(BufferType::SliceParameter(SliceParameter::JPEGBaseline(
            slice,
        )))?,
        context.create_buffer(BufferType::SliceData(data))?,
    ])
}
