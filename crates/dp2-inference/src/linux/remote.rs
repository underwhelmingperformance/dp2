// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fs::File,
    os::{
        fd::{AsFd, BorrowedFd, OwnedFd},
        unix::net::UnixStream as StdUnixStream,
    },
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::Arc,
    time::Duration,
};

use command_fds::{CommandFdExt, FdMapping};
use dp2_core::{
    DepthError, Dimensions, ErrorCause, ExecutionProvider, SourceStop, StopRegistration,
};
use dp2_depth::{
    DepthPro2Config, FocalLengthPolicy, GraphFocal, GraphSpec, ModelGrid, RawDepth, SharedDepth,
    SharedTensor, TensorSession,
};
use dp2_graph::PatchGrid;
use ndarray::ArrayView4;
use rustix::process::{Pid, PidfdFlags, Signal, pidfd_open, pidfd_send_signal};
use tracing::warn;
use zlink::{Connection, proxy, tokio::unix::Stream};

use super::{InferenceError, scope, slot};
use crate::{
    ChildMemoryMax, InferenceServiceError,
    deadline::Deadline,
    interface::{
        Acknowledged, CalibrateReply, FocalInfo, FocalReply, InferReply, LoadReply, LoadSettings,
        MeasureReply, ProviderInfo, SizeInfo, TensorBinding,
    },
};

#[proxy("uk.org.orangesquash.dp2.Inference")]
pub(super) trait InferenceProxy {
    async fn load(
        &mut self,
        settings: &LoadSettings,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<LoadReply, InferenceServiceError>>;
    async fn bind(
        &mut self,
        session: &str,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<Acknowledged, InferenceServiceError>>;
    async fn bind_tensor(
        &mut self,
        session: &str,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<TensorBinding, InferenceServiceError>>;
    async fn bind_output(
        &mut self,
        session: &str,
        buffer: u32,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<TensorBinding, InferenceServiceError>>;
    async fn infer(
        &mut self,
        session: &str,
        focal_length_px: Option<f32>,
        device_input: bool,
        device_output: Option<u32>,
    ) -> zlink::Result<Result<InferReply, InferenceServiceError>>;
    async fn estimate_focal_length(
        &mut self,
        session: &str,
    ) -> zlink::Result<Result<FocalReply, InferenceServiceError>>;
    async fn reset(
        &mut self,
        session: &str,
    ) -> zlink::Result<Result<Acknowledged, InferenceServiceError>>;
    async fn convert(
        &mut self,
        single_precision: &[String],
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<Acknowledged, InferenceServiceError>>;
    async fn measure(
        &mut self,
        settings: &LoadSettings,
        frames: u32,
        focal_length_px: Option<f32>,
        single_precision: &[String],
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<MeasureReply, InferenceServiceError>>;
    async fn calibrate(
        &mut self,
        settings: &LoadSettings,
        frames: u32,
        focal_length_px: Option<f32>,
        #[zlink(fds)] fds: Vec<OwnedFd>,
    ) -> zlink::Result<Result<CalibrateReply, InferenceServiceError>>;
}

/// The name of the session that a [`RemoteSession`] loads in its child,
/// which hosts only that session.
const SESSION: &str = "depth";

/// The runtime that drives a [`RemoteSession`]'s connection. The daemon can
/// drop a session inside an async task, where dropping a Tokio runtime
/// panics, so this shuts the runtime down in the background instead.
pub(super) struct ConnectionRuntime {
    runtime: Option<tokio::runtime::Runtime>,
    shutdown: SourceStop,
}

impl ConnectionRuntime {
    fn new(shutdown: SourceStop) -> std::io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Self {
            runtime: Some(runtime),
            shutdown,
        })
    }

    pub(super) fn block_on<F: Future>(&self, future: F) -> Result<F::Output, InferenceError> {
        self.complete(async {
            tokio::select! {
                biased;
                () = self.shutdown.requested() => Err(InferenceError::Cancelled),
                output = future => Ok(output),
            }
        })?
    }

    fn complete<F: Future>(&self, future: F) -> Result<F::Output, InferenceError> {
        let runtime = self.runtime.as_ref().ok_or(InferenceError::Stopped)?;
        Ok(runtime.block_on(future))
    }
}

impl Drop for ConnectionRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// Owns the process until it has been killed and reaped.
pub(super) struct ChildProcess {
    child: Child,
    _shutdown: StopRegistration,
    scope: Option<scope::Scope>,
}

impl ChildProcess {
    fn new(mut child: Child, shutdown: &SourceStop) -> Result<Self, InferenceError> {
        let pidfd = i32::try_from(child.id())
            .ok()
            .and_then(Pid::from_raw)
            .ok_or(InferenceError::Stopped)
            .and_then(|pid| Ok(pidfd_open(pid, PidfdFlags::empty())?));
        let pidfd = match pidfd {
            Ok(fd) => fd,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
        };
        let registration = shutdown.register(move || {
            let _ = pidfd_send_signal(&pidfd, Signal::KILL);
        });
        Ok(Self {
            child,
            _shutdown: registration,
            scope: None,
        })
    }

    fn id(&self) -> u32 {
        self.child.id()
    }

    /// Kills the child, which stays unreaped until the drop, so its process
    /// ID cannot be reused in the meantime.
    fn kill(&mut self) {
        if let Err(err) = self.child.kill() {
            warn!(error = %err, "could not kill the inference process");
        }
    }

    fn failure(&self, error: InferenceError) -> InferenceError {
        if self.scope.as_ref().is_some_and(scope::Scope::oom_killed) {
            warn!(
                pid = self.id(),
                oom_killed = true,
                "the kernel killed the inference process"
            );
            return InferenceError::OutOfMemory;
        }
        error
    }

    fn hung(&mut self, limit: Duration) -> InferenceError {
        warn!(?limit, "the inference process did not answer in time");
        self.kill();
        self.failure(InferenceError::DeadlineExceeded { limit })
    }

    pub(super) fn reply<T>(
        &self,
        reply: Result<zlink::Result<Result<T, InferenceServiceError>>, InferenceError>,
    ) -> Result<T, InferenceError> {
        match reply {
            Ok(Ok(reply)) => Ok(reply?),
            Ok(Err(error)) => Err(self.failure(error.into())),
            Err(error) => Err(error),
        }
    }
}

impl Drop for ChildProcess {
    fn drop(&mut self) {
        self.kill();
        if let Some(scope) = self.scope.take() {
            scope.stop();
        }
        if let Err(err) = self.child.wait() {
            warn!(error = %err, "could not reap the inference process");
        }
    }
}

/// Whether the child reads the input tensor from a DMA-BUF that it imported
/// into its GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceInput {
    /// The child reads the input slot, because its provider cannot import
    /// the tensor or an import failed.
    Declined,
    /// The child's provider can import the tensor, and no DMA-BUF is bound.
    Unbound,
    /// The child imported the DMA-BUF with this identity.
    Bound(BufferIdentity),
}

/// Whether the child writes the depth into the daemon's depth buffers,
/// which it imported into its GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DeviceOutput {
    /// The child writes the output slot, because its provider cannot import
    /// a depth buffer, or an import or a run into a buffer failed.
    Declined,
    /// The child's provider can import depth buffers.
    Offered {
        /// The buffers that the child has imported. A buffer's position is
        /// its number in the child.
        bound: Vec<BufferIdentity>,
        /// The number that the next buffer replaces once `bound` is full.
        next: usize,
    },
}

/// The largest number of depth buffers that the child imports.
const OUTPUT_BUFFERS: usize = 8;

/// The device and inode of a DMA-BUF. The kernel gives each DMA-BUF a new
/// inode number, so a new buffer never has the identity of an earlier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BufferIdentity {
    device: u64,
    inode: u64,
}

impl BufferIdentity {
    fn of(fd: BorrowedFd<'_>) -> rustix::io::Result<Self> {
        let stat = rustix::fs::fstat(fd)?;
        Ok(Self {
            device: stat.st_dev,
            inode: stat.st_ino,
        })
    }
}

/// A Depth Pro 2 model that runs in a child process. The child serves the
/// inference interface on one end of a socket pair, and the tensors travel
/// through sealed memfds that both processes read and write. A child on
/// `MIGraphX` can instead read the input tensor from the daemon's DMA-BUF.
pub struct RemoteSession {
    // The connection drops before the runtime that drives it.
    connection: Connection<Stream>,
    runtime: ConnectionRuntime,
    child: ChildProcess,
    deadline: Deadline,
    spec: GraphSpec,
    execution_provider: ExecutionProvider,
    focal_model_input: Option<Dimensions>,
    input: OwnedFd,
    output: OwnedFd,
    focal_input: Option<OwnedFd>,
    device_input: DeviceInput,
    device_output: DeviceOutput,
    exported_grid: Option<PatchGrid>,
}

impl RemoteSession {
    /// Starts `executable infer` as the child and loads the model that
    /// `config` names in it. The daemon passes its own executable, so the
    /// child comes from the same build.
    ///
    /// # Errors
    ///
    /// Returns an error when the child cannot start, a model cannot be
    /// opened, or the child cannot load it.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_depth::DepthPro2Config;
    /// use dp2_inference::RemoteSession;
    ///
    /// let _session = RemoteSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    /// )?;
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn start(executable: &Path, config: &DepthPro2Config) -> Result<Self, InferenceError> {
        Self::start_with(
            &ChildSettings::new(executable, ChildMemoryMax::INFERENCE),
            config,
        )
    }

    pub(super) fn start_with(
        child_settings: &ChildSettings,
        config: &DepthPro2Config,
    ) -> Result<Self, InferenceError> {
        let (mut child, runtime, mut connection) = spawn_child(child_settings)?;

        let mut fds: Vec<OwnedFd> = vec![File::open(&config.model_path)?.into()];
        if let FocalLengthPolicy::EstimateWithModel(path) = &config.focal_length {
            fds.push(File::open(path)?.into());
        }
        let settings = load_settings(config, fds.len() == 2);
        let loaded = runtime.block_on(async {
            tokio::time::timeout(Deadline::FIRST, connection.load(&settings, fds)).await
        })?;
        let Ok(loaded) = loaded else {
            return Err(child.hung(Deadline::FIRST));
        };
        let loaded = child.reply(Ok(loaded))?;

        let input_dimensions = Dimensions::new(loaded.input.width, loaded.input.height)?;
        let focal_model_input = loaded
            .focal_model_input
            .map(|size| Dimensions::new(size.width, size.height))
            .transpose()?;
        let input = slot::create("dp2-pixels", 3 * input_dimensions.pixel_count())?;
        let output = slot::create("dp2-depth", input_dimensions.pixel_count())?;
        let focal_input = focal_model_input
            .map(|dims| slot::create("dp2-focal-pixels", 3 * dims.pixel_count()))
            .transpose()?;
        let mut bound = vec![input.try_clone()?, output.try_clone()?];
        if let Some(focal_input) = &focal_input {
            bound.push(focal_input.try_clone()?);
        }
        child.reply(runtime.block_on(connection.bind(SESSION, bound)))?;
        let execution_provider: ExecutionProvider = loaded.execution_provider.into();
        let exported_grid = loaded.exported_grid.map(|grid| PatchGrid {
            rows: grid.rows,
            columns: grid.columns,
        });

        Ok(Self {
            connection,
            runtime,
            child,
            deadline: Deadline::for_provider(execution_provider),
            // The child keeps the graph's tensor names. The estimator needs
            // only the input size and how the graph handles the focal length.
            spec: GraphSpec {
                input_dimensions,
                focal: match loaded.focal {
                    FocalInfo::Input => GraphFocal::Input,
                    FocalInfo::Output => GraphFocal::Output(String::new()),
                    FocalInfo::Absent => GraphFocal::Absent,
                },
                state_specs: Vec::new(),
                depth_output_name: String::new(),
            },
            execution_provider,
            focal_model_input,
            input,
            output,
            focal_input,
            device_input: if execution_provider == ExecutionProvider::Migraphx {
                DeviceInput::Unbound
            } else {
                DeviceInput::Declined
            },
            device_output: if execution_provider == ExecutionProvider::Migraphx {
                DeviceOutput::Offered {
                    bound: Vec::new(),
                    next: 0,
                }
            } else {
                DeviceOutput::Declined
            },
            exported_grid,
        })
    }
}

impl RemoteSession {
    /// The child's process ID.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_depth::DepthPro2Config;
    /// use dp2_inference::RemoteSession;
    ///
    /// let session = RemoteSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    /// )?;
    /// println!("{:?}", session.pid());
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        Some(self.child.id())
    }

    /// Runs the model on `pixels`, as [`TensorSession::infer`] does, and
    /// returns the session's own error. A caller can then tell an error that
    /// the child returned from a child or connection that has failed.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::Service`] when the child returns an error,
    /// and [`InferenceError::DeadlineExceeded`] when the child does not answer
    /// within the session's deadline, after killing the child. Returns
    /// another variant when the child or the connection fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_depth::DepthPro2Config;
    /// use dp2_inference::RemoteSession;
    /// use ndarray::Array4;
    ///
    /// let mut session = RemoteSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    /// )?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let _depth = session.try_infer(&pixels.view(), None)?;
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn try_infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, InferenceError> {
        self.timed_infer(pixels, focal_length_px)
            .map(|(depth, _)| depth)
    }

    pub(super) fn timed_infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<(RawDepth, Duration), InferenceError> {
        write_pixels(self.input.as_fd(), pixels)?;
        self.run(focal_length_px, false)
    }

    /// Runs the model as [`RemoteSession::try_infer`] does. When the child
    /// can import `shared`, it reads the input tensor from that DMA-BUF and
    /// `pixels` stays in this process. The child imports a DMA-BUF once and
    /// imports again when `shared` refers to a different one.
    ///
    /// When the import or a run on the imported tensor fails, the session
    /// runs the frame again from `pixels` and reads the input slot from then
    /// on.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`RemoteSession::try_infer`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use dp2_depth::DepthPro2Config;
    /// use dp2_inference::RemoteSession;
    /// use ndarray::Array4;
    ///
    /// let mut session = RemoteSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    /// )?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let _depth = session.try_infer_shared(&pixels.view(), None, None)?;
    /// # Ok::<(), dp2_inference::InferenceError>(())
    /// ```
    pub fn try_infer_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, InferenceError> {
        let Some(shared) = shared else {
            return self.try_infer(pixels, focal_length_px);
        };
        if !self.bind_shared(shared)? {
            return self.try_infer(pixels, focal_length_px);
        }
        match self.run(focal_length_px, true) {
            Err(InferenceError::Service(err)) => {
                warn!(error = %err, "reading the input tensor from its slot, because the run on the imported tensor failed");
                self.device_input = DeviceInput::Declined;
                self.try_infer(pixels, focal_length_px)
            }
            result => result.map(|(depth, _)| depth),
        }
    }

    /// Runs the model as [`RemoteSession::try_infer_shared`] does. When the
    /// child can import `output`, a DMA-BUF with room for the depth, it
    /// writes the depth into that DMA-BUF on its GPU and the depth never
    /// reaches host memory. The child imports each DMA-BUF once.
    ///
    /// When the import or a run into the DMA-BUF fails, the session runs
    /// the frame again and returns the depth in host memory, and writes the
    /// output slot from then on.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`RemoteSession::try_infer`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::{os::fd::AsFd, path::Path};
    ///
    /// use dp2_depth::{DepthPro2Config, SharedTensor};
    /// use dp2_inference::RemoteSession;
    /// use ndarray::Array4;
    ///
    /// let mut session = RemoteSession::start(
    ///     Path::new("/proc/self/exe"),
    ///     &DepthPro2Config::new("model.onnx"),
    /// )?;
    /// let pixels = Array4::<f32>::zeros((1, 3, 480, 640));
    /// let dma_buf = std::fs::File::open("/dev/null")?;
    /// let output = SharedTensor::new(dma_buf.as_fd(), 480 * 640 * 4);
    /// let _depth = session.try_infer_to_shared(&pixels.view(), None, output, None)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_infer_to_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        output: SharedTensor<'_>,
        focal_length_px: Option<f32>,
    ) -> Result<SharedDepth, InferenceError> {
        let Some(buffer) = self.bind_output(output)? else {
            return self
                .try_infer_shared(pixels, shared, focal_length_px)
                .map(SharedDepth::Host);
        };
        let device_input = match shared {
            Some(shared) => self.bind_shared(shared)?,
            None => false,
        };
        if !device_input {
            write_pixels(self.input.as_fd(), pixels)?;
        }
        match self.request(focal_length_px, device_input, Some(buffer)) {
            Err(InferenceError::Service(err)) => {
                warn!(error = %err, "reading the depth from its slot, because the run into the depth buffer failed");
                self.device_output = DeviceOutput::Declined;
                self.try_infer_shared(pixels, shared, focal_length_px)
                    .map(SharedDepth::Host)
            }
            reply => reply.map(|reply| SharedDepth::Written {
                focal_length_px: reply.focal_length_px,
            }),
        }
    }
}

impl RemoteSession {
    /// The grid that the model was exported with, when the child was asked
    /// to fit the grid and the model has one.
    pub(super) const fn exported_grid(&self) -> Option<PatchGrid> {
        self.exported_grid
    }

    /// Whether the child can still write the depth into a depth buffer.
    pub(super) fn writes_shared_tensors(&self) -> bool {
        self.device_output != DeviceOutput::Declined
    }

    /// Makes sure that the child has imported `shared`, and returns whether
    /// it has. A child that cannot import it is not asked again.
    fn bind_shared(&mut self, shared: SharedTensor<'_>) -> Result<bool, InferenceError> {
        let identity = match self.device_input {
            DeviceInput::Declined => return Ok(false),
            DeviceInput::Bound(bound) => {
                let identity = BufferIdentity::of(shared.dma_buf())?;
                if identity == bound {
                    return Ok(true);
                }
                identity
            }
            DeviceInput::Unbound => BufferIdentity::of(shared.dma_buf())?,
        };
        let fds = vec![shared.dma_buf().try_clone_to_owned()?];
        let binding = self.child.reply(
            self.runtime
                .block_on(self.connection.bind_tensor(SESSION, fds)),
        )?;
        self.device_input = if binding.imported {
            DeviceInput::Bound(identity)
        } else {
            DeviceInput::Declined
        };
        Ok(binding.imported)
    }

    /// Makes sure that the child has imported `output`, and returns the
    /// buffer's number in the child, or `None` when the child writes the
    /// output slot. A child that cannot import a buffer is not asked again.
    fn bind_output(&mut self, output: SharedTensor<'_>) -> Result<Option<u32>, InferenceError> {
        let DeviceOutput::Offered { bound, next } = &mut self.device_output else {
            return Ok(None);
        };
        let identity = BufferIdentity::of(output.dma_buf())?;
        if let Some(buffer) = bound.iter().position(|bound| *bound == identity) {
            return Ok(u32::try_from(buffer).ok());
        }
        let buffer = if bound.len() < OUTPUT_BUFFERS {
            bound.len()
        } else {
            *next
        };
        let Ok(number) = u32::try_from(buffer) else {
            return Ok(None);
        };
        let fds = vec![output.dma_buf().try_clone_to_owned()?];
        let binding = self.child.reply(
            self.runtime
                .block_on(self.connection.bind_output(SESSION, number, fds)),
        )?;
        if !binding.imported {
            self.device_output = DeviceOutput::Declined;
            return Ok(None);
        }
        if buffer < bound.len() {
            bound[buffer] = identity;
            *next = (buffer + 1) % OUTPUT_BUFFERS;
        } else {
            bound.push(identity);
        }
        Ok(Some(number))
    }

    /// Asks the child to run the model on the input slot, or on the imported
    /// tensor when `device_input` is true, and to write the depth to the
    /// output slot, or into the depth buffer with the number `device_output`.
    fn request(
        &mut self,
        focal_length_px: Option<f32>,
        device_input: bool,
        device_output: Option<u32>,
    ) -> Result<InferReply, InferenceError> {
        let request = self
            .connection
            .infer(SESSION, focal_length_px, device_input, device_output);
        self.runtime.block_on(Self::infer_reply(
            &mut self.child,
            &mut self.deadline,
            request,
        ))?
    }

    /// Asks the child to run the model on the input slot, or on the imported
    /// tensor when `device_input` is true, and reads the depth from the
    /// output slot.
    fn run(
        &mut self,
        focal_length_px: Option<f32>,
        device_input: bool,
    ) -> Result<(RawDepth, Duration), InferenceError> {
        let reply = self.request(focal_length_px, device_input, None)?;
        // The depth map takes these shared values as they are, so the slot
        // is read straight into them.
        let mut values_meters: Arc<[f32]> =
            std::iter::repeat_n(0.0, self.spec.input_dimensions.pixel_count()).collect();
        slot::read(self.output.as_fd(), Arc::make_mut(&mut values_meters))?;
        Ok((
            RawDepth {
                values_meters,
                focal_length_px: reply.focal_length_px,
            },
            Duration::from_nanos(reply.elapsed_ns),
        ))
    }

    async fn infer_reply(
        child: &mut ChildProcess,
        deadline: &mut Deadline,
        request: impl Future<Output = zlink::Result<Result<InferReply, InferenceServiceError>>>,
    ) -> Result<InferReply, InferenceError> {
        let limit = deadline.limit();
        let started = tokio::time::Instant::now();
        let reply = tokio::time::timeout(limit, request)
            .await
            .map_err(|_| child.hung(limit))?;
        let reply = child.reply(Ok(reply))?;
        deadline.record(started.elapsed());
        Ok(reply)
    }
}

/// The settings of `Load` for `config`. `focal_model` is whether the call
/// also passes a focal length model.
pub(super) fn load_settings(config: &DepthPro2Config, focal_model: bool) -> LoadSettings {
    LoadSettings {
        session: SESSION.to_owned(),
        execution_provider: config.execution_provider.as_str().to_owned(),
        provider_libraries: config
            .provider_libraries
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect(),
        ort_dylib: config
            .ort_dylib_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        compiled_model_dir: config
            .compiled_model_dir
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        intra_threads: config
            .intra_threads
            .and_then(|threads| u32::try_from(threads).ok()),
        focal_model,
        gpu_address: config.gpu_address.map(|address| address.to_string()),
        excluded_providers: config
            .excluded_providers
            .iter()
            .copied()
            .map(ProviderInfo::from)
            .collect(),
        fit_grid: config.grid == ModelGrid::Fitted,
        frames: config.frames.map(|frames| SizeInfo {
            width: frames.width(),
            height: frames.height(),
        }),
    }
}

#[derive(Debug, Clone)]
pub(super) struct ChildSettings {
    executable: PathBuf,
    pub(super) memory_max: ChildMemoryMax,
    pub(super) shutdown: SourceStop,
}

impl ChildSettings {
    pub(super) fn new(executable: impl Into<PathBuf>, memory_max: ChildMemoryMax) -> Self {
        Self {
            executable: executable.into(),
            memory_max,
            shutdown: SourceStop::new(),
        }
    }

    pub(super) fn check_shutdown(&self) -> Result<(), InferenceError> {
        if self.shutdown.is_requested() {
            return Err(InferenceError::Cancelled);
        }
        Ok(())
    }
}

/// Starts `executable infer` with one end of a socket pair as its Varlink
/// socket, puts it in a scope of its own, and connects to it.
pub(super) fn spawn_child(
    settings: &ChildSettings,
) -> Result<(ChildProcess, ConnectionRuntime, Connection<Stream>), InferenceError> {
    settings.check_shutdown()?;
    let (ours, theirs) = StdUnixStream::pair()?;
    let mut command = Command::new(&settings.executable);
    command
        .arg("infer")
        .env("LISTEN_FDS", "1")
        .env("LISTEN_FDNAMES", "varlink")
        .env_remove("LISTEN_PID")
        .env_remove("NOTIFY_SOCKET")
        .fd_mappings(vec![FdMapping {
            parent_fd: theirs.into(),
            child_fd: 3,
        }])
        .map_err(|_| InferenceError::NoSocket)?;
    settings.check_shutdown()?;
    let mut child = ChildProcess::new(command.spawn()?, &settings.shutdown)?;
    // The command keeps the child's end open until it drops. Closing it here
    // lets this process see the connection close when the child exits.
    drop(command);

    let runtime = ConnectionRuntime::new(settings.shutdown.clone())?;
    settings.check_shutdown()?;
    // Finish placement even if the stop callback kills the child midway.
    // Dropping the D-Bus reply would lose the slice that systemd may have
    // created.
    child.scope = runtime.complete(scope::place(child.id(), settings.memory_max))?;
    ours.set_nonblocking(true)?;
    let connection = runtime.block_on(async {
        let stream = tokio::net::UnixStream::from_std(ours)?;
        Ok::<_, InferenceError>(Connection::new(stream.try_into()?))
    })??;
    Ok((child, runtime, connection))
}

fn depth_error(error: impl Into<InferenceError>) -> DepthError {
    DepthError::Inference(ErrorCause::new(error.into()))
}

/// Writes the values of `pixels` in row-major order to the slot `fd`,
/// straight from the array when it is laid out that way.
fn write_pixels(fd: BorrowedFd<'_>, pixels: &ArrayView4<'_, f32>) -> rustix::io::Result<()> {
    match pixels.as_slice() {
        Some(values) => slot::write(fd, values),
        None => slot::write(fd, &pixels.iter().copied().collect::<Vec<_>>()),
    }
}

impl TensorSession for RemoteSession {
    fn graph_spec(&self) -> &GraphSpec {
        &self.spec
    }

    fn execution_provider(&self) -> ExecutionProvider {
        self.execution_provider
    }

    fn focal_model_input(&self) -> Option<Dimensions> {
        self.focal_model_input
    }

    fn infer(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        self.try_infer(pixels, focal_length_px).map_err(depth_error)
    }

    fn reads_shared_tensors(&self) -> bool {
        self.device_input != DeviceInput::Declined
    }

    fn infer_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        focal_length_px: Option<f32>,
    ) -> Result<RawDepth, DepthError> {
        self.try_infer_shared(pixels, shared, focal_length_px)
            .map_err(depth_error)
    }

    fn writes_shared_tensors(&self) -> bool {
        self.writes_shared_tensors()
    }

    fn infer_to_shared(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
        shared: Option<SharedTensor<'_>>,
        output: SharedTensor<'_>,
        focal_length_px: Option<f32>,
    ) -> Result<SharedDepth, DepthError> {
        self.try_infer_to_shared(pixels, shared, output, focal_length_px)
            .map_err(depth_error)
    }

    fn estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, DepthError> {
        self.try_estimate_focal_length(pixels).map_err(depth_error)
    }

    fn reset(&mut self) {
        let reply = self.runtime.block_on(self.connection.reset(SESSION));
        if let Err(error) = self.child.reply(reply)
            && !matches!(error, InferenceError::Cancelled)
        {
            warn!(%error, "the inference process could not reset");
        }
    }
}

impl RemoteSession {
    pub(super) fn try_estimate_focal_length(
        &mut self,
        pixels: &ArrayView4<'_, f32>,
    ) -> Result<Option<f32>, InferenceError> {
        let Some(focal_input) = &self.focal_input else {
            return Ok(None);
        };
        write_pixels(focal_input.as_fd(), pixels)?;
        let reply = self.child.reply(
            self.runtime
                .block_on(self.connection.estimate_focal_length(SESSION)),
        )?;
        Ok(reply.focal_length_px)
    }
}

#[cfg(test)]
mod tests {
    use std::{future, pin::pin, process::Command, time::Duration};

    use assert_matches::assert_matches;
    use dp2_core::{ExecutionProvider, SourceStop};
    use futures_util::poll;
    use pretty_assertions::assert_eq;
    use tokio::{sync::oneshot, time};

    use super::{ChildProcess, Deadline, InferReply, InferenceError, RemoteSession};

    /// A child process that does nothing until the test kills it.
    fn idle_child() -> ChildProcess {
        let child = Command::new("sleep")
            .arg("3600")
            .spawn()
            .expect("sleep starts");
        ChildProcess::new(child, &SourceStop::new()).expect("the child gets a pidfd")
    }

    #[tokio::test(start_paused = true)]
    async fn a_migraphx_first_call_that_never_replies_times_out() {
        let mut child = idle_child();
        let mut deadline = Deadline::for_provider(ExecutionProvider::Migraphx);
        let hung = RemoteSession::infer_reply(&mut child, &mut deadline, future::pending()).await;

        assert_matches!(hung, Err(InferenceError::DeadlineExceeded { limit }) => {
            assert_eq!(limit, Duration::from_mins(20));
        });
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_migraphx_first_reply_does_not_extend_the_steady_deadline() {
        let mut child = idle_child();
        let mut deadline = Deadline::for_provider(ExecutionProvider::Migraphx);
        {
            let (finish, reply) = oneshot::channel();
            let mut first = pin!(RemoteSession::infer_reply(
                &mut child,
                &mut deadline,
                async { Ok(Ok(reply.await.expect("the compiler finishes"))) }
            ));

            assert!(poll!(first.as_mut()).is_pending());
            time::advance(Duration::from_secs(301)).await;
            assert!(poll!(first.as_mut()).is_pending());
            let completed = InferReply {
                focal_length_px: None,
                elapsed_ns: 301_000_000_000,
            };
            assert!(finish.send(completed).is_ok());
            assert_matches!(
                first.await,
                Ok(InferReply {
                    focal_length_px: None,
                    elapsed_ns: 301_000_000_000
                })
            );
        }

        let completed = InferReply {
            focal_length_px: None,
            elapsed_ns: 50_000_000,
        };
        RemoteSession::infer_reply(&mut child, &mut deadline, future::ready(Ok(Ok(completed))))
            .await
            .expect("the second inference finishes");
        let hung = RemoteSession::infer_reply(&mut child, &mut deadline, future::pending()).await;

        assert_matches!(hung, Err(InferenceError::DeadlineExceeded { limit }) => {
            assert_eq!(limit, Duration::from_secs(2));
        });
    }
}
