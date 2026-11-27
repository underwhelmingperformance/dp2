// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#[cfg(target_os = "linux")]
mod camera_seat;

use std::{
    env,
    io::Write,
    os::unix::net::UnixListener as StdUnixListener,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Arc, OnceLock},
    thread,
};

use clap::Parser;
use dp2_core::{
    AsyncDepthEstimator, Clock, DeferredVideoSink, DownloadPolicy, DynamicDepthEstimator,
    DynamicVideoSource, EffectRegistry, InputFrames, JobId, ModelId, Pipeline, PipelineController,
    PipelineStatus, SettingsStore, SinkInfo, SourceName, SourceTarget, SystemClock, ThreadedDepth,
    UserSettings, VideoFrame, VideoSink, VideoSource,
};
use dp2_depth::{
    EstimatorLoader, ModelManager, VariantSupport, default_compiled_model_dir,
    default_model_cache_dir,
};
#[cfg(not(target_os = "linux"))]
use dp2_depth::{OnnxEstimatorLoader, load_onnx_runtime};
use dp2_gpu::{GpuEffect, GpuImporter, LazyGpuContext};
use dp2_pipewire::{PipeWireConnection, PipeWireSourceManager};
use dp2_varlink::{
    Dp2VarlinkClient, JobResultInfo, ModelJobInfo, RefreshStatusInfo, serve_from_systemd_or_socket,
    serve_on_listener,
};
use tokio::sync::oneshot;
use tracing::{error, info, warn};

use crate::{
    AppError, Cli, Command, RefreshFailure, RunArgs, StartupSource, default_varlink_socket,
    init_tracing,
    settings::{FileSettingsStore, NoSettingsDirectory, startup_download_policy},
};

/// Entry point invoked by `main`.
///
/// # Examples
///
/// ```no_run
/// let _code = dp2::entry();
/// ```
pub fn entry() -> ExitCode {
    let filter = std::env::var("DP2_LOG")
        .ok()
        .or_else(|| std::env::var("RUST_LOG").ok());
    init_tracing(filter.as_deref());

    let cli = Cli::parse();
    let xdg_runtime_dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            error!(error = %err, "failed to build Tokio runtime");
            return ExitCode::FAILURE;
        }
    };

    let mut stdout = std::io::stdout().lock();
    match runtime.block_on(run_command(cli, xdg_runtime_dir.as_deref(), &mut stdout)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(error = %err, "command failed");
            ExitCode::FAILURE
        }
    }
}

/// Executes a parsed [`Cli`] command with injected runtime directory and output
/// stream.
///
/// # Errors
///
/// Returns [`AppError`] when configuration, PipeWire, depth inference, or
/// Varlink IPC fails.
///
/// # Examples
///
/// ```no_run
/// use clap::Parser;
/// use dp2::{Cli, run_command};
///
/// # async fn example() -> Result<(), dp2::AppError> {
/// let cli = Cli::try_parse_from(["dp2", "status", "--socket", "/tmp/dp2.sock"]).unwrap();
/// let mut out = Vec::new();
/// run_command(cli, None, &mut out).await?;
/// # Ok(())
/// # }
/// ```
pub async fn run_command<W: Write>(
    cli: Cli,
    xdg_runtime_dir: Option<&Path>,
    writer: &mut W,
) -> Result<(), AppError> {
    match cli.command {
        Command::Run(args) => run_daemon(&args, xdg_runtime_dir).await,
        Command::Infer => run_inference_child().await,
        other => run_control_command(other, xdg_runtime_dir, writer).await,
    }
}

/// Serves the depth model to the daemon that started this process. The
/// child builds its own runtime, so it runs on a blocking thread.
#[cfg(target_os = "linux")]
async fn run_inference_child() -> Result<(), AppError> {
    // The daemon tells the child which GPU it uses, so the child never opens
    // Vulkan itself.
    LazyGpuContext::set_shared_policy(dp2_gpu::GpuPolicy::Off);
    tokio::task::spawn_blocking(dp2_inference::serve_child).await??;
    Ok(())
}

#[cfg(not(target_os = "linux"))]
#[expect(clippy::unused_async, reason = "matches the Linux version's signature")]
async fn run_inference_child() -> Result<(), AppError> {
    Err(AppError::InferenceUnsupported)
}

/// Reads the saved settings and returns the download policy to start with and
/// where to save changes to it.
fn download_settings(locked: bool) -> (DownloadPolicy, Arc<dyn SettingsStore>) {
    let xdg_config = env::var_os("XDG_CONFIG_HOME").map(PathBuf::from);
    let home = env::var_os("HOME").map(PathBuf::from);
    let Some(path) = FileSettingsStore::default_path(xdg_config.as_deref(), home.as_deref()) else {
        warn!("no settings directory, so setting changes last until the daemon exits");
        return (
            startup_download_policy(locked, UserSettings::default()),
            Arc::new(NoSettingsDirectory),
        );
    };
    let store = FileSettingsStore::new(path);
    let saved = store.load().unwrap_or_else(|err| {
        warn!(error = %err, "using the default settings");
        UserSettings::default()
    });
    (startup_download_policy(locked, saved), Arc::new(store))
}

fn user_cache_dir() -> Option<PathBuf> {
    let xdg_cache = env::var_os("XDG_CACHE_HOME").map(PathBuf::from);
    let home = env::var_os("HOME").map(PathBuf::from);
    default_model_cache_dir(xdg_cache.as_deref(), home.as_deref())
}

fn user_compiled_model_dir() -> Option<PathBuf> {
    let xdg_cache = env::var_os("XDG_CACHE_HOME").map(PathBuf::from);
    let home = env::var_os("HOME").map(PathBuf::from);
    default_compiled_model_dir(xdg_cache.as_deref(), home.as_deref())
}

/// Logs a followed model job at info level when its state changes and when
/// its download passes another percent.
fn job_logger() -> impl FnMut(&ModelJobInfo) {
    let mut last_state = None;
    let mut last_percent = None;
    move |job| {
        if last_state != Some(job.state) {
            last_state = Some(job.state);
            info!(job = job.id, state = ?job.state, model = job.model, "model job update");
        }
        if let (Some(received), Some(total)) = (job.received_bytes, job.total_bytes)
            && total > 0
        {
            let percent = received.saturating_mul(100) / total;
            if last_percent != Some(percent) {
                last_percent = Some(percent);
                info!(
                    job = job.id,
                    model = job.model,
                    percent,
                    received,
                    total,
                    "downloading"
                );
            }
        }
    }
}

/// Writes a finished job and turns a failed or cancelled job, or a refresh
/// that could not refresh every model, into an error.
fn finish_job<W: Write>(writer: &mut W, job: &ModelJobInfo) -> Result<(), AppError> {
    write_json_line(writer, job)?;
    if job.result == Some(JobResultInfo::Done) {
        let failures: Vec<RefreshFailure> = job
            .refresh_results
            .iter()
            .filter(|result| {
                matches!(
                    result.status,
                    RefreshStatusInfo::Failed | RefreshStatusInfo::FallbackCached
                )
            })
            .map(|result| RefreshFailure {
                id: ModelId::new(result.id.as_str()),
                reason: result.message.clone(),
            })
            .collect();
        if failures.is_empty() {
            return Ok(());
        }
        return Err(AppError::RefreshIncomplete { failures });
    }
    Err(AppError::JobFailed {
        id: JobId::from(job.id),
        reason: job
            .message
            .clone()
            .unwrap_or_else(|| format!("{:?}", job.result)),
    })
}

async fn connect_client(
    socket: Option<&Path>,
    xdg_runtime_dir: Option<&Path>,
) -> Result<Dp2VarlinkClient, AppError> {
    let path = default_varlink_socket(socket, xdg_runtime_dir)?;
    Ok(Dp2VarlinkClient::connect(&path).await?)
}

fn command_socket(command: &Command) -> Option<&Path> {
    match command {
        Command::Run(args) => args.varlink_socket.as_deref(),
        Command::Infer => None,
        Command::Status(args)
        | Command::ListEffects(args)
        | Command::GetEffect(args)
        | Command::ListSources(args)
        | Command::ListModels(args)
        | Command::RefreshModels(args)
        | Command::ListJobs(args)
        | Command::ResetDepth(args)
        | Command::Stop(args)
        | Command::Start(args)
        | Command::Shutdown(args) => args.socket.as_deref(),
        Command::SetEffect { socket, .. }
        | Command::SetSource { socket, .. }
        | Command::ImportVideo { socket, .. }
        | Command::RemoveVideo { socket, .. }
        | Command::SetModel { socket, .. }
        | Command::DownloadModel { socket, .. }
        | Command::CancelJob { socket, .. }
        | Command::WatchJob { socket, .. }
        | Command::RemoveModel { socket, .. }
        | Command::SetDownloads { socket, .. }
        | Command::Preview { socket, .. } => socket.socket.as_deref(),
    }
}

async fn run_control_command<W: Write>(
    command: Command,
    xdg_runtime_dir: Option<&Path>,
    writer: &mut W,
) -> Result<(), AppError> {
    let mut client = connect_client(command_socket(&command), xdg_runtime_dir).await?;
    match command {
        Command::Run(_) | Command::Infer => unreachable!("handled by run_command"),
        Command::Status(_) => write_json_line(writer, &client.get_status().await?),
        Command::ListEffects(_) => write_json_line(writer, &client.list_effects().await?),
        Command::GetEffect(_) => write_json_line(writer, &client.get_effect().await?),
        Command::SetEffect { effect, .. } => write_json_line(
            writer,
            &client.set_effect(&effect.into_effect_config()?).await?,
        ),
        Command::ListSources(_) => write_json_line(writer, &client.list_sources().await?),
        Command::SetSource { name, .. } => write_json_line(
            writer,
            &client
                .set_source(name.as_ref().map(SourceName::as_str))
                .await?,
        ),
        Command::ImportVideo {
            path, no_select, ..
        } => {
            let imported = client
                .import_video(&path.to_string_lossy(), !no_select)
                .await?;
            write_json_line(writer, &imported)
        }
        Command::RemoveVideo { name, .. } => {
            client.remove_video(name.as_str()).await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::ListModels(_) => write_json_line(writer, &client.list_models(None).await?.models),
        Command::SetModel { id, .. } => {
            let job = client.follow_set_model(id.as_str(), job_logger()).await?;
            finish_job(writer, &job)
        }
        Command::DownloadModel { id, .. } => {
            let job = client
                .follow_download_model(id.as_str(), job_logger())
                .await?;
            finish_job(writer, &job)
        }
        Command::RefreshModels(_) => {
            let job = client.follow_refresh_models(job_logger()).await?;
            finish_job(writer, &job)
        }
        Command::ListJobs(_) => write_json_line(writer, &client.list_jobs().await?),
        Command::WatchJob { id, .. } => {
            let job = client.follow_job(id.into(), job_logger()).await?;
            finish_job(writer, &job)
        }
        Command::RemoveModel { id, .. } => {
            client.remove_model(id.as_str()).await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::SetDownloads { downloads, .. } => {
            client.set_downloads_allowed(downloads.allows()).await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::CancelJob { id, .. } => {
            client.cancel_job(id.into()).await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::Preview {
            max_width, stage, ..
        } => write_json_line(writer, &client.get_preview(stage, Some(max_width)).await?),
        Command::ResetDepth(_) => {
            client.reset_depth_state().await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::Stop(_) => {
            client.stop().await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::Start(_) => {
            client.start().await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
        Command::Shutdown(_) => {
            client.shutdown().await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
    }
}

/// Loads each model in a `dp2 infer` child process, as
/// `docs/inference-process.md` describes, so the daemon never loads ONNX
/// Runtime.
#[cfg(target_os = "linux")]
fn estimator_loader(args: &RunArgs) -> Arc<dyn EstimatorLoader> {
    let loader = dp2_inference::ChildEstimatorLoader::new("/proc/self/exe")
        .with_memory_max(args.inference_memory_max());
    let xdg_state = env::var_os("XDG_STATE_HOME").map(PathBuf::from);
    let home = env::var_os("HOME").map(PathBuf::from);
    let Some(path) =
        crate::outcomes::FileProviderOutcomes::default_path(xdg_state.as_deref(), home.as_deref())
    else {
        return Arc::new(loader);
    };
    Arc::new(loader.with_outcomes(Arc::new(crate::outcomes::FileProviderOutcomes::new(path))))
}

/// Loads each model in the daemon's process, where memfds and pidfds do not
/// exist for a child process.
#[cfg(not(target_os = "linux"))]
fn estimator_loader(args: &RunArgs) -> Arc<dyn EstimatorLoader> {
    // Vulkan can load an older libstdc++ than ONNX Runtime needs, so ONNX
    // Runtime loads before anything opens the GPU.
    if let Err(err) = load_onnx_runtime(&args.depth_template()) {
        warn!(error = %err, "could not load ONNX Runtime, so depth models will not load");
    }
    Arc::new(OnnxEstimatorLoader)
}

/// The pipeline's input frames, which the model manager calibrates variants
/// on. The manager is built before the controller that contains it, so the
/// controller arrives afterwards, and until then there are no frames.
#[derive(Default)]
struct PipelineInput(OnceLock<PipelineController>);

impl InputFrames for PipelineInput {
    fn latest_input(&self) -> Option<Arc<VideoFrame>> {
        self.0.get()?.latest_input()
    }
}

/// Allocates the virtual camera's buffers on the GPU, so a GPU frame reaches
/// the consumer without a copy through the CPU. The memory exists only on
/// Linux.
#[cfg(target_os = "linux")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "other platforms have no GPU output memory and return None"
)]
fn output_allocator() -> Option<Arc<dyn dp2_core::OutputMemoryAllocator>> {
    Some(Arc::new(dp2_gpu::GpuOutputAllocator::new(
        LazyGpuContext::shared(),
    )))
}

#[cfg(not(target_os = "linux"))]
fn output_allocator() -> Option<Arc<dyn dp2_core::OutputMemoryAllocator>> {
    None
}

/// Makes model variants in `dp2 infer` children, which exist only on Linux.
#[cfg(target_os = "linux")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "other platforms have no child maker and return None"
)]
fn variant_support(args: &RunArgs, input: Arc<PipelineInput>) -> Option<VariantSupport> {
    Some(VariantSupport {
        maker: Arc::new(
            dp2_inference::ChildVariantMaker::new("/proc/self/exe").with_memory_limits(
                args.inference_memory_max(),
                args.variant_worker_memory_max(),
            ),
        ),
        frames: input,
    })
}

#[cfg(not(target_os = "linux"))]
fn variant_support(_args: &RunArgs, _input: Arc<PipelineInput>) -> Option<VariantSupport> {
    None
}

/// The importer of camera frames, which decodes Motion JPEG with VA-API
/// when the decoder's thread starts.
#[cfg(target_os = "linux")]
fn frame_importer() -> GpuImporter {
    let importer = GpuImporter::new(LazyGpuContext::shared());
    match dp2_vaapi::VaapiJpegDecoder::new() {
        Ok(decoder) => importer.with_jpeg_decoder(Arc::new(decoder)),
        Err(err) => {
            warn!(error = %err, "decoding Motion JPEG on the CPU");
            importer
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn frame_importer() -> GpuImporter {
    GpuImporter::new(LazyGpuContext::shared())
}

async fn run_daemon(args: &RunArgs, xdg_runtime_dir: Option<&Path>) -> Result<(), AppError> {
    let mut args = args.clone();
    args.compiled_model_dir = args.compiled_model_dir.or_else(user_compiled_model_dir);
    let args = &args;
    LazyGpuContext::set_shared_policy(args.gpu.into());
    let loader = estimator_loader(args);
    let fallback_socket =
        default_varlink_socket(args.varlink_socket.as_deref(), xdg_runtime_dir).ok();
    let sink_cfg = args.sink_config()?;
    let sink_dims = sink_cfg.dimensions;
    let sink_info = SinkInfo {
        name: sink_cfg.node_name.clone(),
        description: sink_cfg.node_description.clone(),
    };
    let connection = PipeWireConnection::connect_with_outputs(
        args.pipewire_remote.as_deref(),
        Arc::new(frame_importer()),
        output_allocator(),
    )?;
    let sink_connection = connection.clone();
    let sink = DeferredVideoSink::new(sink_info, move || {
        Ok(sink_connection.open_output(sink_cfg.clone())?)
    });

    let source_manager = Arc::new(PipeWireSourceManager::new(connection, sink_dims));

    let default_cache = user_cache_dir();
    let cache = args.model_cache(default_cache.as_deref())?;
    let (catalog, primary_model_id) = args.model_catalog_with_cache(cache.as_ref());

    let (downloads, settings) = download_settings(args.no_auto_download || cache.is_none());
    let input = Arc::new(PipelineInput::default());
    let (manager, manager_task) = ModelManager::new(
        catalog,
        cache,
        downloads,
        settings,
        loader,
        variant_support(args, Arc::clone(&input)),
    );
    let controller =
        PipelineController::builder(effect_registry(), args.initial_effect()?, sink.info())
            .sources(source_manager)
            .output_device(sink.device())
            .models(Arc::new(manager))
            .end_of_stream(args.end_of_stream())
            .build()?;
    if input.0.set(controller.clone()).is_err() {
        warn!("the model manager already has the pipeline's input");
    }
    let manager_runner = tokio::spawn(manager_task.run(Arc::new(controller.clone())));
    if let Some(id) = primary_model_id {
        if let Err(err) = controller.select_model(&id) {
            warn!(model = %id, error = %err, "could not queue the initial model");
        }
    } else {
        warn!("starting without a Depth Pro 2 model; select one via Varlink");
    }

    match args.startup_source() {
        StartupSource::Idle => {}
        StartupSource::Default => {
            if let Err(err) = controller.switch_source(&SourceTarget::Default) {
                warn!(error = %err, "no initial PipeWire camera available; waiting for selection");
            }
        }
        StartupSource::Named(name) => {
            controller
                .switch_source(&SourceTarget::Named(name))
                .map_err(|err| AppError::Pipeline(err.into()))?;
        }
    }

    let source = DynamicVideoSource::new(None, controller.clone());
    let estimator = ThreadedDepth::spawn(DynamicDepthEstimator::new(None, controller.clone()))?;

    #[cfg(target_os = "linux")]
    let camera_seat_monitor = tokio::spawn(camera_seat::monitor(controller.clone()));

    let status = run_pipeline_and_serve(
        source,
        sink,
        estimator,
        SystemClock::new(),
        controller,
        VarlinkListener::SystemdOrPath(fallback_socket.as_deref()),
    )
    .await;
    #[cfg(target_os = "linux")]
    camera_seat_monitor.abort();
    manager_runner.abort();
    let status = status?;

    info!(frames = status.frames_processed, "pipeline stopped cleanly");
    Ok(())
}

/// Runs an injected [`Pipeline`] on a dedicated worker thread concurrently with
/// the Varlink control server and `Ctrl+C` shutdown handler.
///
/// # Errors
///
/// Returns [`AppError`] if the pipeline or Varlink server encounters an error.
///
/// # Examples
///
/// ```
/// use std::{os::unix::net::UnixListener, time::Duration};
///
/// use dp2::run_pipeline_with_varlink;
/// use dp2_core::{
///     EffectConfig, EffectRegistry, PipelineController, VideoSink, VideoSource,
///     testing::{FakeClock, FakeDepthEstimator, FakeVideoSource, SpyVideoSink},
/// };
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let listener = UnixListener::bind(dir.path().join("dp2.sock"))?;
/// let source = FakeVideoSource::empty("in", "Input");
/// let sink = SpyVideoSink::new("out", "Output");
/// let controller = PipelineController::new(
///     EffectRegistry::with_builtin_effects(),
///     EffectConfig::Passthrough,
///     sink.info(),
/// )?;
/// let status = run_pipeline_with_varlink(
///     source,
///     sink,
///     FakeDepthEstimator::constant(2.0, 500.0),
///     FakeClock::with_step(Duration::from_millis(1)),
///     controller,
///     listener,
/// )
/// .await?;
/// assert_eq!(status.frames_processed, 0);
/// # Ok(())
/// # }
/// ```
pub async fn run_pipeline_with_varlink<S, K, D, C>(
    source: S,
    sink: K,
    estimator: D,
    clock: C,
    controller: PipelineController,
    listener: StdUnixListener,
) -> Result<PipelineStatus, AppError>
where
    S: VideoSource + 'static,
    K: VideoSink + 'static,
    D: AsyncDepthEstimator + 'static,
    C: Clock + 'static,
{
    run_pipeline_and_serve(
        source,
        sink,
        estimator,
        clock,
        controller,
        VarlinkListener::Bound(listener),
    )
    .await
}

/// Where the daemon accepts Varlink connections.
enum VarlinkListener<'a> {
    /// The socket that systemd passes in, or else a new socket bound at the
    /// path.
    SystemdOrPath(Option<&'a Path>),
    /// A socket that the caller has already bound.
    Bound(StdUnixListener),
}

async fn run_pipeline_and_serve<S, K, D, C>(
    source: S,
    sink: K,
    estimator: D,
    clock: C,
    controller: PipelineController,
    listener: VarlinkListener<'_>,
) -> Result<PipelineStatus, AppError>
where
    S: VideoSource + 'static,
    K: VideoSink + 'static,
    D: AsyncDepthEstimator + 'static,
    C: Clock + 'static,
{
    let (done_tx, done_rx) = oneshot::channel::<Result<PipelineStatus, dp2_core::PipelineError>>();
    let pipeline_controller = controller.clone();

    let worker = thread::Builder::new()
        .name("dp2-pipeline".into())
        .spawn(move || {
            let mut pipeline = Pipeline::new(source, sink, estimator, clock, pipeline_controller);
            let _ = done_tx.send(pipeline.run());
        })?;

    let reopener = tokio::spawn(reopen_lost_sources(controller.clone()));
    let ctrl_c_controller = controller.clone();
    let mut done_rx = done_rx;
    let mut pipeline_result: Option<Result<PipelineStatus, dp2_core::PipelineError>> = None;

    let shutdown_signal = async {
        tokio::select! {
            res = &mut done_rx => {
                pipeline_result = res.ok();
            }
            _ = tokio::signal::ctrl_c() => {
                info!("received interrupt signal, stopping pipeline");
                ctrl_c_controller.request_shutdown();
            }
        }
    };

    let server_result = match listener {
        VarlinkListener::SystemdOrPath(path) => {
            serve_from_systemd_or_socket(path, controller, shutdown_signal).await
        }
        VarlinkListener::Bound(listener) => {
            serve_on_listener(listener, controller, shutdown_signal).await
        }
    };

    let status = if let Some(res) = pipeline_result {
        res?
    } else {
        done_rx.await.map_err(|_| AppError::PipelinePanicked)??
    };

    reopener.abort();
    worker.join().map_err(|_| AppError::PipelinePanicked)?;
    server_result?;
    Ok(status)
}

/// Each time the list of sources changes, opens the selected source again if
/// it was lost, as when its camera is unplugged and plugged in again.
async fn reopen_lost_sources(controller: PipelineController) {
    let mut changes = controller.subscribe_sources();
    loop {
        changes.changed().await;
        let controller = controller.clone();
        match tokio::task::spawn_blocking(move || controller.reopen_lost_source()).await {
            Ok(Ok(_)) => {}
            Ok(Err(err)) => warn!(error = %err, "could not open the lost video source again"),
            Err(err) => warn!(error = %err, "the task that reopens lost video sources failed"),
        }
    }
}

fn write_json_line<W: Write, T: serde::Serialize>(
    writer: &mut W,
    value: &T,
) -> Result<(), AppError> {
    serde_json::to_writer(&mut *writer, value)?;
    writeln!(writer)?;
    Ok(())
}

/// The built-in effects, wrapped to run on the GPU when Vulkan offers a
/// hardware device. Machines without a GPU use the CPU effects.
fn effect_registry() -> EffectRegistry {
    let context = LazyGpuContext::shared();
    EffectRegistry::with_builtin_effects()
        .with_decorator(move |effect| GpuEffect::wrap(&context, effect))
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use dp2_core::{
        Dimensions, EffectConfig, PixelFormat, SourceError, SourceInfo, VideoFrame, VideoSource,
        testing::{FakeClock, FakeDepthEstimator, SpyVideoSink},
    };
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn a_refresh_that_kept_a_cached_copy_is_incomplete() {
        let job = ModelJobInfo {
            id: 3,
            kind: dp2_varlink::JobKindInfo::RefreshModels,
            model: None,
            state: dp2_varlink::JobStateInfo::Finished,
            result: Some(JobResultInfo::Done),
            received_bytes: None,
            total_bytes: None,
            message: None,
            refresh_results: vec![
                dp2_varlink::ModelRefreshInfo {
                    id: "s".into(),
                    status: RefreshStatusInfo::UpToDate,
                    message: None,
                },
                dp2_varlink::ModelRefreshInfo {
                    id: "b".into(),
                    status: RefreshStatusInfo::FallbackCached,
                    message: Some("offline".into()),
                },
            ],
        };
        let mut written = Vec::new();

        let finished = finish_job(&mut written, &job);

        assert_matches::assert_matches!(
            finished,
            Err(AppError::RefreshIncomplete { failures })
                if failures == [RefreshFailure {
                    id: ModelId::new("b"),
                    reason: Some("offline".into()),
                }]
        );
    }

    struct ChannelSource {
        info: SourceInfo,
        rx: mpsc::Receiver<VideoFrame>,
    }

    impl VideoSource for ChannelSource {
        fn info(&self) -> Option<SourceInfo> {
            Some(self.info.clone())
        }

        fn next_frame(&mut self) -> Result<Option<VideoFrame>, SourceError> {
            Ok(self.rx.recv().ok())
        }

        fn frame_rate(&self) -> Option<dp2_core::FrameRate> {
            None
        }
    }

    fn refresh_job(statuses: &[RefreshStatusInfo]) -> ModelJobInfo {
        ModelJobInfo {
            id: 3,
            kind: dp2_varlink::JobKindInfo::RefreshModels,
            model: None,
            state: dp2_varlink::JobStateInfo::Finished,
            result: Some(JobResultInfo::Done),
            received_bytes: None,
            total_bytes: None,
            message: None,
            refresh_results: statuses
                .iter()
                .map(|status| dp2_varlink::ModelRefreshInfo {
                    id: "s".into(),
                    status: *status,
                    message: Some("offline".into()),
                })
                .collect(),
        }
    }

    #[test]
    fn a_refresh_that_could_not_refresh_a_model_is_an_error() {
        let mut out = Vec::new();
        let all_fine = finish_job(&mut out, &refresh_job(&[RefreshStatusInfo::UpToDate]));
        let kept_cached = finish_job(&mut out, &refresh_job(&[RefreshStatusInfo::FallbackCached]));

        assert!(all_fine.is_ok());
        assert_eq!(
            kept_cached.map_err(|err| err.to_string()),
            Err("could not refresh every model: s (offline)".to_owned())
        );
    }

    #[tokio::test]
    async fn cli_commands_control_running_pipeline_over_varlink()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let socket_path = dir.path().join("dp2-app-test.sock");

        let (frame_tx, frame_rx) = mpsc::channel();
        let source = ChannelSource {
            info: SourceInfo {
                name: SourceName::new("fake-cam")?,
                description: "Fake Camera".into(),
            },
            rx: frame_rx,
        };
        let sink = SpyVideoSink::new("dp2-depth", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::default(),
            sink.info(),
        )?;

        let listener = StdUnixListener::bind(&socket_path)?;
        let daemon = run_pipeline_with_varlink(
            source,
            sink,
            FakeDepthEstimator::horizontal_gradient(1.0, 4.0, 500.0),
            FakeClock::with_step(Duration::from_millis(2)),
            controller,
            listener,
        );

        let driver = async {
            let frame1 = VideoFrame::packed(
                Dimensions::new(2, 1)?,
                PixelFormat::Rgb8,
                1,
                1,
                vec![10, 20, 30, 40, 50, 60],
            )?;
            frame_tx.send(frame1)?;

            let mut out = Vec::new();
            let swap_cli = Cli::try_parse_from([
                "dp2",
                "set-effect",
                "--socket",
                socket_path.to_str().expect("UTF-8 socket path"),
                "passthrough",
            ])?;
            run_command(swap_cli, None, &mut out).await?;
            let swap_json: serde_json::Value = serde_json::from_slice(&out)?;
            assert_eq!(swap_json["id"], "passthrough");

            let frame2 = VideoFrame::packed(
                Dimensions::new(2, 1)?,
                PixelFormat::Rgb8,
                2,
                2,
                vec![70, 80, 90, 100, 110, 120],
            )?;
            frame_tx.send(frame2)?;
            drop(frame_tx);

            Ok::<(), Box<dyn std::error::Error>>(())
        };

        let (daemon_res, driver_res) = tokio::join!(daemon, driver);
        driver_res?;
        let final_status = daemon_res?;
        assert_eq!(final_status.frames_processed, 2);
        assert_eq!(final_status.active_effect, EffectConfig::Passthrough);
        Ok(())
    }
}
