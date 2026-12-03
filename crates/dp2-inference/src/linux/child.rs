// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::{BTreeMap, HashMap},
    error::Error,
    io::Write,
    os::{
        fd::{AsFd, AsRawFd, OwnedFd},
        unix::net::UnixStream as StdUnixStream,
    },
    path::{Path, PathBuf},
    time::Instant,
};

use dp2_core::{Dimensions, ExecutionProvider, PciAddress};
use dp2_depth::{
    DepthPro2Config, DepthSession, ExecutionProviderPreference, FocalLengthPolicy, GraphFocal,
    ModelGrid, ModelInput, StateMemory, state_output_name,
};
use dp2_graph::{GraphError, Model, Overflow};
use ndarray::ArrayView4;
use rustix::net::{AddressFamily, SocketType};
use tracing::{info, warn};
use zlink::{Connection, Server, Service, interface};

use super::{InferenceError, fitted_model::FittedModel, hip::ImportedTensor, measure, slot};
use crate::{
    InferenceServiceError,
    interface::{
        Acknowledged, CalibrateReply, FocalInfo, FocalReply, GridInfo, InferReply, LoadReply,
        LoadSettings, MeasureReply, NodeError, ProviderInfo, SizeInfo, TensorBinding,
        TensorMagnitude,
    },
};

/// The slots of a session, and buffers for reading them.
struct Slots {
    input: OwnedFd,
    output: OwnedFd,
    focal_input: Option<OwnedFd>,
    pixels: Vec<f32>,
    focal_pixels: Vec<f32>,
}

struct ChildSession {
    session: DepthSession,
    slots: Option<Slots>,
    /// The GPU that the daemon runs on, which a HIP import must match.
    gpu_address: Option<PciAddress>,
    /// The daemon's input tensor in HIP's memory, after `BindTensor`.
    imported: Option<ImportedTensor>,
    /// The daemon's depth buffers in HIP's memory by number, after
    /// `BindOutput`.
    outputs: BTreeMap<u32, ImportedTensor>,
}

/// The largest number of depth buffers that a session imports. The daemon
/// numbers its buffers below this.
const OUTPUT_BUFFERS: u32 = 8;

#[derive(Default)]
struct InferenceInterface {
    sessions: HashMap<String, ChildSession>,
}

impl InferenceInterface {
    fn session(&mut self, name: &str) -> Result<&mut ChildSession, InferenceServiceError> {
        self.sessions
            .get_mut(name)
            .ok_or_else(|| InferenceServiceError::UnknownSession {
                session: name.to_owned(),
            })
    }
}

/// `error` and its sources, separated by colons.
pub(super) fn describe(error: &dyn Error) -> String {
    let mut description = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        description.push_str(": ");
        description.push_str(&cause.to_string());
        source = cause.source();
    }
    description
}

/// The inputs and outputs of `model` that contain a streaming graph's state.
/// A variant passes them between frames in half precision.
fn state_tensors(model: &Model) -> Result<Vec<String>, GraphError> {
    let (inputs, outputs) = model.interface()?;
    Ok(inputs
        .iter()
        .filter_map(|input| {
            let output = state_output_name(&input.name)?;
            outputs
                .iter()
                .any(|candidate| candidate.name == output)
                .then(|| [input.name.clone(), output])
        })
        .flatten()
        .collect())
}

fn conversion_failed(error: impl Error) -> InferenceServiceError {
    InferenceServiceError::ConversionFailed {
        description: describe(&error),
    }
}

fn calibration_failed(error: impl Error) -> InferenceServiceError {
    InferenceServiceError::CalibrationFailed {
        description: describe(&error),
    }
}

/// A memfd that contains `bytes`, which ONNX Runtime can open through
/// `/proc/self/fd`.
pub(super) fn memfd_with(name: &str, bytes: &[u8]) -> std::io::Result<OwnedFd> {
    let fd = rustix::fs::memfd_create(name, rustix::fs::MemfdFlags::CLOEXEC)?;
    let mut file = std::fs::File::from(fd);
    file.write_all(bytes)?;
    Ok(file.into())
}

/// The configuration for a model at `model_path`, from the settings of a
/// `Load` or `Calibrate` call.
fn config_from(
    settings: &LoadSettings,
    model_path: PathBuf,
    focal_length: FocalLengthPolicy,
) -> Result<DepthPro2Config, InferenceServiceError> {
    let execution_provider = settings
        .execution_provider
        .parse::<ExecutionProviderPreference>()
        .map_err(|_| InferenceServiceError::UnknownExecutionProvider {
            execution_provider: settings.execution_provider.clone(),
        })?;
    Ok(DepthPro2Config {
        model_path,
        ort_dylib_path: settings.ort_dylib.as_ref().map(PathBuf::from),
        focal_length,
        intra_threads: settings.intra_threads.map(|threads| threads as usize),
        execution_provider,
        provider_libraries: settings
            .provider_libraries
            .iter()
            .map(PathBuf::from)
            .collect(),
        compiled_model_dir: settings.compiled_model_dir.as_ref().map(PathBuf::from),
        gpu_address: settings
            .gpu_address
            .as_deref()
            .and_then(|address| address.parse().ok()),
        excluded_providers: settings
            .excluded_providers
            .iter()
            .copied()
            .map(ExecutionProvider::from)
            .collect(),
        state_memory: StateMemory::default(),
        // The child has already given the model its grid.
        grid: ModelGrid::Exported,
        frames: None,
        released_variant: None,
    })
}

/// The path through which the child opens the file for `fd`.
pub(super) fn fd_path(fd: &OwnedFd) -> PathBuf {
    Path::new("/proc/self/fd").join(fd.as_raw_fd().to_string())
}

fn wrong_descriptors(expected: usize, received: usize) -> InferenceServiceError {
    InferenceServiceError::WrongDescriptors {
        expected: u32::try_from(expected).unwrap_or(u32::MAX),
        received: u32::try_from(received).unwrap_or(u32::MAX),
    }
}

fn slot_failed(errno: rustix::io::Errno) -> InferenceServiceError {
    InferenceServiceError::SlotFailed {
        description: errno.to_string(),
    }
}

const fn size(dimensions: Dimensions) -> SizeInfo {
    SizeInfo {
        width: dimensions.width(),
        height: dimensions.height(),
    }
}

#[expect(
    clippy::unused_async,
    clippy::unused_async_trait_impl,
    reason = "zlink::interface awaits every generated method handler"
)]
#[interface(
    interface = "uk.org.orangesquash.dp2.Inference",
    types = [FocalInfo, GridInfo, LoadSettings, ProviderInfo, SizeInfo, TensorMagnitude, NodeError]
)]
impl InferenceInterface {
    async fn load(
        &mut self,
        settings: LoadSettings,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<LoadReply, InferenceServiceError> {
        let expected = if settings.focal_model { 2 } else { 1 };
        if fds.len() != expected {
            return Err(wrong_descriptors(expected, fds.len()));
        }
        let focal_length = fds.get(1).map_or_else(FocalLengthPolicy::default, |fd| {
            FocalLengthPolicy::EstimateWithModel(fd_path(fd))
        });
        let model = if settings.fit_grid {
            FittedModel::of(&fd_path(&fds[0]), settings.frames)
        } else {
            FittedModel::default()
        };
        let model_path = model.rewritten.as_ref().unwrap_or(&fds[0]);
        let config = config_from(&settings, fd_path(model_path), focal_length)?;
        let gpu_address = config.gpu_address;
        let session =
            DepthSession::load(&config).map_err(|err| InferenceServiceError::LoadFailed {
                description: describe(&err),
            })?;
        let spec = session.graph_spec();
        let reply = LoadReply {
            input: size(spec.input_dimensions),
            focal: match spec.focal {
                GraphFocal::Input => FocalInfo::Input,
                GraphFocal::Output(_) => FocalInfo::Output,
                GraphFocal::Absent => FocalInfo::Absent,
            },
            focal_model_input: session.focal_model_input().map(size),
            execution_provider: session.execution_provider().into(),
            exported_grid: model.exported.map(|grid| GridInfo {
                rows: grid.rows,
                columns: grid.columns,
            }),
        };
        info!(session = settings.session, "loaded a model");
        self.sessions.insert(
            settings.session,
            ChildSession {
                session,
                slots: None,
                gpu_address,
                imported: None,
                outputs: BTreeMap::new(),
            },
        );
        Ok(reply)
    }

    /// Imports the daemon's input tensor, a DMA-BUF, so `Infer` reads it on
    /// the GPU. Only a session on the `MIGraphX` plugin's device imports it;
    /// every other session replies that it did not.
    async fn bind_tensor(
        &mut self,
        session: String,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<TensorBinding, InferenceServiceError> {
        let child = self.session(&session)?;
        let [dma_buf] =
            <[OwnedFd; 1]>::try_from(fds).map_err(|fds| wrong_descriptors(1, fds.len()))?;
        child.imported = None;
        if child.session.execution_provider() != ExecutionProvider::Migraphx {
            return Ok(TensorBinding { imported: false });
        }
        match ImportedTensor::import(dma_buf.as_fd(), child.gpu_address) {
            Ok(imported) => {
                info!(session, "imported the input tensor into HIP");
                child.imported = Some(imported);
                Ok(TensorBinding { imported: true })
            }
            Err(err) => {
                warn!(session, error = %err, "reading the input tensor from its slot, because HIP could not import it");
                Ok(TensorBinding { imported: false })
            }
        }
    }

    /// Imports one of the daemon's depth buffers, a DMA-BUF, as the buffer
    /// with the number `buffer`, so `Infer` can write the depth into it on
    /// the GPU. An earlier import with that number is dropped. Only a
    /// session on the `MIGraphX` plugin's device imports it; every other
    /// session replies that it did not.
    async fn bind_output(
        &mut self,
        session: String,
        buffer: u32,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<TensorBinding, InferenceServiceError> {
        let child = self.session(&session)?;
        let [dma_buf] =
            <[OwnedFd; 1]>::try_from(fds).map_err(|fds| wrong_descriptors(1, fds.len()))?;
        child.outputs.remove(&buffer);
        if buffer >= OUTPUT_BUFFERS
            || child.session.execution_provider() != ExecutionProvider::Migraphx
        {
            return Ok(TensorBinding { imported: false });
        }
        match ImportedTensor::import(dma_buf.as_fd(), child.gpu_address) {
            Ok(imported) => {
                info!(session, buffer, "imported a depth buffer into HIP");
                child.outputs.insert(buffer, imported);
                Ok(TensorBinding { imported: true })
            }
            Err(err) => {
                warn!(session, buffer, error = %err, "writing the depth to its slot, because HIP could not import the depth buffer");
                Ok(TensorBinding { imported: false })
            }
        }
    }

    async fn bind(
        &mut self,
        session: String,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<Acknowledged, InferenceServiceError> {
        let child = self.session(&session)?;
        let expected = if child.session.focal_model_input().is_some() {
            3
        } else {
            2
        };
        if fds.len() != expected {
            return Err(wrong_descriptors(expected, fds.len()));
        }
        let mut fds = fds.into_iter();
        let (Some(input), Some(output)) = (fds.next(), fds.next()) else {
            return Err(wrong_descriptors(expected, 0));
        };
        child.slots = Some(Slots {
            input,
            output,
            focal_input: fds.next(),
            pixels: Vec::new(),
            focal_pixels: Vec::new(),
        });
        Ok(Acknowledged { ok: true })
    }

    /// Runs the model on the input slot, or on the imported tensor when
    /// `device_input` is true. Writes the depth to the output slot, or into
    /// the imported depth buffer with the number `device_output` when the
    /// call gives one.
    async fn infer(
        &mut self,
        session: String,
        focal_length_px: Option<f32>,
        device_input: bool,
        device_output: Option<u32>,
    ) -> Result<InferReply, InferenceServiceError> {
        let child = self.session(&session)?;
        let slots = child
            .slots
            .as_mut()
            .ok_or_else(|| InferenceServiceError::NotBound {
                session: session.clone(),
            })?;
        let dims = child.session.graph_spec().input_dimensions;
        let (width, height) = (dims.width() as usize, dims.height() as usize);
        let started = Instant::now();
        let imported;
        let host;
        let input = if device_input {
            imported = child
                .imported
                .as_ref()
                .and_then(|imported| imported.device_tensor(3 * width * height))
                .ok_or_else(|| InferenceServiceError::NoImportedTensor {
                    session: session.clone(),
                })?;
            ModelInput::Device(&imported)
        } else {
            slots.pixels.resize(3 * width * height, 0.0);
            slot::read(slots.input.as_fd(), &mut slots.pixels).map_err(slot_failed)?;
            host = ArrayView4::from_shape((1, 3, height, width), &slots.pixels).map_err(|err| {
                InferenceServiceError::InferFailed {
                    description: err.to_string(),
                }
            })?;
            ModelInput::Host(&host)
        };
        let infer_failed = |err: &dyn Error| InferenceServiceError::InferFailed {
            description: describe(err),
        };
        let reply = |focal_length_px| InferReply {
            focal_length_px,
            elapsed_ns: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        };
        let Some(buffer) = device_output else {
            // The depth goes from ONNX Runtime's output straight into the
            // slot.
            let output = slots.output.as_fd();
            let (written, focal_length_px) = child
                .session
                .infer_from(input, focal_length_px, |depth| slot::write(output, depth))
                .map_err(|err| infer_failed(&err))?;
            let reply = reply(focal_length_px);
            written.map_err(slot_failed)?;
            return Ok(reply);
        };
        let output =
            child
                .outputs
                .get(&buffer)
                .ok_or_else(|| InferenceServiceError::NoOutputBuffer {
                    session: session.clone(),
                    buffer,
                })?;
        let mut depth = output.output_tensor(width * height).ok_or_else(|| {
            InferenceServiceError::NoOutputBuffer {
                session: session.clone(),
                buffer,
            }
        })?;
        let focal_length_px = child
            .session
            .infer_into(input, &mut depth, focal_length_px)
            .map_err(|err| infer_failed(&err))?;
        output.synchronize().map_err(|err| infer_failed(&err))?;
        Ok(reply(focal_length_px))
    }

    async fn estimate_focal_length(
        &mut self,
        session: String,
    ) -> Result<FocalReply, InferenceServiceError> {
        let child = self.session(&session)?;
        let Some(dims) = child.session.focal_model_input() else {
            return Ok(FocalReply {
                focal_length_px: None,
            });
        };
        let slots = child
            .slots
            .as_mut()
            .ok_or_else(|| InferenceServiceError::NotBound {
                session: session.clone(),
            })?;
        let Some(focal_input) = &slots.focal_input else {
            return Err(InferenceServiceError::NotBound { session });
        };
        let (width, height) = (dims.width() as usize, dims.height() as usize);
        slots.focal_pixels.resize(3 * width * height, 0.0);
        slot::read(focal_input.as_fd(), &mut slots.focal_pixels).map_err(slot_failed)?;
        let pixels =
            ArrayView4::from_shape((1, 3, height, width), &slots.focal_pixels).map_err(|err| {
                InferenceServiceError::InferFailed {
                    description: err.to_string(),
                }
            })?;
        let focal_length_px = child
            .session
            .estimate_focal_length(&pixels)
            .map_err(|err| InferenceServiceError::InferFailed {
                description: describe(&err),
            })?;
        Ok(FocalReply { focal_length_px })
    }

    async fn calibrate(
        &mut self,
        settings: LoadSettings,
        frames: u32,
        focal_length_px: Option<f32>,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<CalibrateReply, InferenceServiceError> {
        let [model_fd, frames_fd] =
            <[OwnedFd; 2]>::try_from(fds).map_err(|fds| wrong_descriptors(2, fds.len()))?;
        let model = Model::load(&fd_path(&model_fd)).map_err(calibration_failed)?;
        let floats: Vec<String> = model
            .intermediate_tensors()
            .map_err(calibration_failed)?
            .into_iter()
            .filter(|tensor| tensor.element_type == "FLOAT")
            .map(|tensor| tensor.name)
            .collect();
        let names: Vec<&str> = floats.iter().map(String::as_str).collect();
        let exposed = model.exposing(&names).map_err(calibration_failed)?;
        let exposed_fd =
            memfd_with("dp2-exposed-model", &exposed.encode()).map_err(calibration_failed)?;

        let config = DepthPro2Config {
            execution_provider: ExecutionProviderPreference::Cpu,
            ..config_from(
                &settings,
                fd_path(&exposed_fd),
                FocalLengthPolicy::default(),
            )?
        };
        let mut session = DepthSession::load(&config).map_err(calibration_failed)?;
        let dims = session.graph_spec().input_dimensions;
        let frame_len = 3 * dims.pixel_count();
        let mut pixels = vec![0.0; frame_len * frames as usize];
        slot::read(frames_fd.as_fd(), &mut pixels).map_err(calibration_failed)?;

        let mut magnitudes = BTreeMap::new();
        for frame in pixels.chunks_exact(frame_len) {
            let view = ArrayView4::from_shape(
                (1, 3, dims.height() as usize, dims.width() as usize),
                frame,
            )
            .map_err(calibration_failed)?;
            session
                .calibrate(&view, focal_length_px, &mut magnitudes)
                .map_err(calibration_failed)?;
        }
        let single_precision = model
            .single_precision_nodes(&magnitudes, Overflow::Protected)
            .map_err(calibration_failed)?;
        let single_precision_in_range = model
            .single_precision_nodes(&magnitudes, Overflow::LeftToBackend)
            .map_err(calibration_failed)?;
        info!(
            tensors = magnitudes.len(),
            frames,
            ?single_precision,
            ?single_precision_in_range,
            "calibrated a model"
        );
        Ok(CalibrateReply {
            single_precision,
            single_precision_in_range,
            magnitudes: magnitudes
                .into_iter()
                .map(|(tensor, magnitude)| TensorMagnitude {
                    tensor,
                    magnitude: (!magnitude.is_nan()).then_some(f64::from(magnitude)),
                })
                .collect(),
        })
    }

    async fn measure(
        &mut self,
        settings: LoadSettings,
        frames: u32,
        focal_length_px: Option<f32>,
        single_precision: Vec<String>,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<MeasureReply, InferenceServiceError> {
        let [model_fd, frames_fd] =
            <[OwnedFd; 2]>::try_from(fds).map_err(|fds| wrong_descriptors(2, fds.len()))?;
        let config = config_from(&settings, fd_path(&model_fd), FocalLengthPolicy::default())?;
        measure::measure(
            &config,
            &frames_fd,
            frames,
            focal_length_px,
            &single_precision,
        )
        .map(|errors| MeasureReply { errors })
    }

    async fn convert(
        &mut self,
        single_precision: Vec<String>,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> Result<Acknowledged, InferenceServiceError> {
        let [model_fd, output_fd] =
            <[OwnedFd; 2]>::try_from(fds).map_err(|fds| wrong_descriptors(2, fds.len()))?;
        let kept: Vec<&str> = single_precision.iter().map(String::as_str).collect();
        let model = Model::load(&fd_path(&model_fd)).map_err(conversion_failed)?;
        let state = state_tensors(&model).map_err(conversion_failed)?;
        let state: Vec<&str> = state.iter().map(String::as_str).collect();
        let converted = model
            .to_float16_with_boundary(&kept, &state)
            .map_err(conversion_failed)?;
        std::fs::File::from(output_fd)
            .write_all(&converted.encode())
            .map_err(conversion_failed)?;
        info!(
            single_precision = kept.len(),
            "converted a model to half precision"
        );
        Ok(Acknowledged { ok: true })
    }

    async fn reset(&mut self, session: String) -> Result<Acknowledged, InferenceServiceError> {
        self.session(&session)?.session.reset();
        Ok(Acknowledged { ok: true })
    }

    async fn unload(&mut self, session: String) -> Result<Acknowledged, InferenceServiceError> {
        self.sessions
            .remove(&session)
            .ok_or(InferenceServiceError::UnknownSession { session })?;
        Ok(Acknowledged { ok: true })
    }
}

#[derive(Service)]
#[zlink(
    vendor = "dp2",
    product = "dp2 inference process",
    version = "0.1.0",
    url = "https://github.com/underwhelmingperformance/dp2"
)]
struct InferenceService(InferenceInterface);

/// A listener that accepts no connections. The child serves only the
/// connection that the daemon passed to it, and its server returns when that
/// connection closes.
#[derive(Debug, Default)]
struct NoListener {
    closed: bool,
}

impl zlink::Listener for NoListener {
    type Socket = zlink::tokio::unix::Stream;

    /// Reports once that no connections will come. zlink's contract requires
    /// every later call to pend forever, and a listener that reports it
    /// again keeps the server from serving its connection.
    async fn accept(&mut self) -> zlink::Result<Option<Connection<Self::Socket>>> {
        if self.closed {
            std::future::pending::<()>().await;
        }
        self.closed = true;
        Ok(None)
    }
}

/// Serves the inference interface on the connected socket that the daemon
/// passed as the first `LISTEN_FDS` descriptor, until the daemon closes it.
/// `dp2 infer` runs this in the child.
///
/// # Errors
///
/// Returns an error when the process has no connected Unix socket in
/// `LISTEN_FDS`, or the connection fails.
///
/// # Examples
///
/// ```no_run
/// dp2_inference::serve_child()?;
/// # Ok::<(), dp2_inference::InferenceError>(())
/// ```
pub fn serve_child() -> Result<(), InferenceError> {
    let stream: StdUnixStream = listenfd::ListenFd::from_env()
        .take_custom(
            0,
            i32::from(AddressFamily::UNIX.as_raw()),
            i32::try_from(SocketType::STREAM.as_raw()).map_err(|_| InferenceError::NoSocket)?,
            "connected Unix stream socket",
        )?
        .ok_or(InferenceError::NoSocket)?;
    stream.set_nonblocking(true)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let stream = tokio::net::UnixStream::from_std(stream)?;
        let connection = Connection::new(stream.try_into()?);
        let server = Server::new(
            NoListener::default(),
            InferenceService(InferenceInterface::default()),
        )
        .with_connections([connection]);
        server.run().await?;
        Ok(())
    })
}
