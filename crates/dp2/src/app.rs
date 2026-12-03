// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#[cfg(target_os = "linux")]
mod camera_seat;
mod standby;

use std::{
    env,
    io::Write,
    os::unix::net::UnixListener as StdUnixListener,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

use clap::Parser;
use dp2_core::{
    AsyncDepthEstimator, CameraState, ChangeNotifier, ChangeSubscription, Clock, DeferredVideoSink,
    DepthError, DynamicDepthEstimator, DynamicVideoSource, EffectConfig, EffectRegistry, IdleDelay,
    InputFrames, InputPreviewDemand, JobId, ModelId, MotionCompensation, OutputPreviewDemand,
    Pipeline, PipelineController, PipelineStatus, SettingsStore, SinkInfo, SourceName, SourceStop,
    SourceTarget, SystemClock, ThreadedDepth, VideoFrame, VideoSink, VideoSource,
};
use dp2_depth::{
    EstimatorLoader, HfModelSource, ModelManager, ModelManagerTask, VariantSupport,
    default_compiled_model_dir, default_model_cache_dir,
};
#[cfg(not(target_os = "linux"))]
use dp2_depth::{OnnxEstimatorLoader, load_onnx_runtime};
use dp2_gpu::{GpuEffect, GpuEffectOptions, GpuImporter, LazyGpuContext};
use dp2_pipewire::{PipeWireConnection, PipeWireSourceManager};
use dp2_varlink::{
    Dp2VarlinkClient, JobResultInfo, ModelJobInfo, RefreshStatusInfo, serve_from_systemd_or_socket,
    serve_on_listener,
};
use tokio::{sync::oneshot, task::JoinHandle};
use tracing::{error, info, warn};

use crate::{
    AppError, RefreshFailure,
    cli::{Cli, Command, MotionCompensationArg, RunArgs, StartupSource, default_varlink_socket},
    lifecycle::Lifecycle,
    observability::init_tracing,
    settings::{
        FileSettingsStore, NoSettingsDirectory, RememberedChoices, SavedSettings,
        startup_download_policy,
    },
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

    let daemon = matches!(cli.command, Command::Run(_));
    let mut stdout = std::io::stdout().lock();
    let result = runtime.block_on(run_command(cli, xdg_runtime_dir.as_deref(), &mut stdout));
    if daemon {
        runtime.shutdown_background();
    }
    match result {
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
async fn run_command<W: Write>(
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

/// The settings file, when the daemon has one, and what it contained at
/// start-up.
struct Settings {
    saved: SavedSettings,
    file: Option<Arc<FileSettingsStore>>,
}

impl Settings {
    /// Reads the saved settings. Without a settings directory, and when the
    /// file cannot be read, the daemon starts with the defaults.
    fn open() -> Self {
        let xdg_config = env::var_os("XDG_CONFIG_HOME").map(PathBuf::from);
        let home = env::var_os("HOME").map(PathBuf::from);
        let Some(path) = FileSettingsStore::default_path(xdg_config.as_deref(), home.as_deref())
        else {
            warn!("no settings directory, so setting changes last until the daemon exits");
            return Self {
                saved: SavedSettings::default(),
                file: None,
            };
        };
        let file = FileSettingsStore::new(path);
        let saved = file.load().unwrap_or_else(|err| {
            warn!(error = %err, "using the default settings");
            SavedSettings::default()
        });
        Self {
            saved,
            file: Some(Arc::new(file)),
        }
    }

    /// Where the model manager saves the settings that it changes.
    fn store(&self) -> Arc<dyn SettingsStore> {
        match &self.file {
            Some(file) => Arc::clone(file) as Arc<dyn SettingsStore>,
            None => Arc::new(NoSettingsDirectory),
        }
    }
}

/// Opens or selects the source that the daemon starts with. `remembered`
/// contains the camera that the daemon used last, and whether the camera was
/// switched on.
///
/// A source that the command line gives must open. Otherwise the remembered
/// camera takes the place of the default camera, and the default camera is
/// used if the remembered one has gone. A daemon that starts idle opens no
/// source: it starts with the remembered camera selected, on standby if the
/// camera was switched on and off otherwise. A reader or `Start` then opens
/// that camera. With `standby_after` set to never, no task would wake a
/// camera on standby, so the camera starts switched off.
fn open_startup_source(
    controller: &PipelineController,
    source: StartupSource,
    remembered: &RememberedChoices,
    standby_after: IdleDelay,
) -> Result<(), AppError> {
    let select_remembered = |name: &SourceName| {
        controller
            .switch_source(&SourceTarget::Named(name.clone()))
            .inspect_err(|err| {
                warn!(source = %name, error = %err, "the camera that was used last is not available");
            })
            .is_ok()
    };
    match (source, remembered.source.as_ref()) {
        (StartupSource::Named(name), _) => {
            controller
                .switch_source(&SourceTarget::Named(name))
                .map_err(|err| AppError::Pipeline(err.into()))?;
        }
        (StartupSource::Idle, None) => {}
        (StartupSource::Idle, Some(name)) => {
            if remembered.camera_on == Some(true) && standby_after != IdleDelay::Never {
                controller.stand_by();
            } else {
                controller.stop();
            }
            select_remembered(name);
        }
        (StartupSource::Default, Some(name)) if select_remembered(name) => {}
        (StartupSource::Default, _) => {
            if let Err(err) = controller.switch_source(&SourceTarget::Default) {
                warn!(error = %err, "no initial PipeWire camera available; waiting for selection");
            }
        }
    }
    Ok(())
}

/// Opens the device of a camera that starts on standby. Such a camera reads
/// no frame until an application reads it, and an application can read only
/// a camera that is listed.
fn list_camera_on_standby<K, F>(controller: &PipelineController, sink: &mut DeferredVideoSink<K, F>)
where
    K: VideoSink + 'static,
    F: FnMut() -> Result<K, dp2_core::SinkError> + Send,
{
    if controller.status().state == CameraState::Standby
        && let Err(err) = sink.open()
    {
        warn!(error = %err, "could not list the camera that starts on standby");
    }
}

/// Selects the model that the daemon starts with, if there is one. A model
/// whose files are local loads when a frame first needs depth, so a daemon
/// that starts with its camera off or on standby loads no model.
fn select_startup_model(controller: &PipelineController, model: Option<&ModelId>) {
    let Some(id) = model else {
        warn!("starting without a Depth Pro 2 model; select one via Varlink");
        return;
    };
    if let Err(err) = controller.select_model_on_demand(id) {
        warn!(model = %id, error = %err, "could not select the initial model");
    }
}

/// The effect that the daemon starts with: the effect that the command line
/// chooses, or else the remembered effect if `registry` can still build it,
/// or else the default.
fn initial_effect(
    args: &RunArgs,
    registry: &EffectRegistry,
    remembered: Option<&EffectConfig>,
) -> Result<EffectConfig, DepthError> {
    if args.chooses_effect() {
        return args.initial_effect();
    }
    match remembered {
        Some(effect) if registry.build(effect).is_ok() => Ok(effect.clone()),
        Some(effect) => {
            warn!(
                effect = %effect.id(),
                "starting with the default effect, because the remembered effect cannot be built"
            );
            args.initial_effect()
        }
        None => args.initial_effect(),
    }
}

/// The choices to remember while the pipeline's status is `status`: the
/// active effect, the active model once a model is active, the source once
/// the pipeline has one that `is_camera` accepts, and whether the camera is
/// switched on.
fn choices_to_remember(
    remembered: &RememberedChoices,
    status: &PipelineStatus,
    is_camera: impl FnOnce(&SourceName) -> bool,
) -> RememberedChoices {
    let source = status
        .source
        .as_ref()
        .map(|source| &source.name)
        .filter(|&name| remembered.source.as_ref() == Some(name) || is_camera(name))
        .or(remembered.source.as_ref())
        .cloned();
    RememberedChoices {
        source,
        model: status
            .active_model
            .as_ref()
            .map(|model| model.id.clone())
            .or_else(|| remembered.model.clone()),
        effect: Some(status.active_effect.clone()),
        motion_compensation: Some(status.motion_compensation),
        standby_after: Some(status.standby_after),
        release_model_after: Some(status.release_model_after),
        camera_on: match status.state {
            CameraState::Stopped => Some(false),
            CameraState::Exited => remembered.camera_on,
            CameraState::Standby
            | CameraState::WaitingForSource
            | CameraState::WaitingForModel
            | CameraState::Streaming => Some(true),
        },
    }
}

/// Whether the daemon starts with motion compensation on: as the command
/// line says, or else as it was when the daemon last ran, or else on.
fn startup_motion_compensation(
    requested: Option<MotionCompensationArg>,
    remembered: Option<bool>,
) -> bool {
    requested
        .map(MotionCompensationArg::is_on)
        .or(remembered)
        .unwrap_or(true)
}

/// How long the camera stays on while nothing reads it, until a setting
/// says otherwise.
const DEFAULT_STANDBY_AFTER: IdleDelay = IdleDelay::After(Duration::from_secs(10));
/// How long the depth model stays loaded while the camera publishes no
/// frames, until a setting says otherwise.
const DEFAULT_RELEASE_MODEL_AFTER: IdleDelay = IdleDelay::After(Duration::from_secs(300));

/// The delay that the daemon starts with: as the command line says, or else
/// as it was when the daemon last ran, or else `default`.
fn startup_delay(
    requested: Option<IdleDelay>,
    remembered: Option<IdleDelay>,
    default: IdleDelay,
) -> IdleDelay {
    requested.or(remembered).unwrap_or(default)
}

/// Saves the user's choices whenever they change, so the daemon starts with
/// them again. The task saves once more after shutdown is requested, because
/// a choice can change in the same moment.
async fn remember_choices(
    controller: PipelineController,
    store: Arc<FileSettingsStore>,
    mut remembered: RememberedChoices,
    shutdown: SourceStop,
) {
    let mut changes = controller.subscribe_status();
    let mut unsaved = None;
    let mut stopping = false;
    loop {
        let choices = choices_to_remember(&remembered, &controller.status(), |name| {
            controller.list_sources().is_ok_and(|sources| {
                sources.iter().any(|source| {
                    source.name == *name && source.kind == dp2_core::SourceKind::Camera
                })
            })
        });
        if choices != remembered && unsaved.as_ref() != Some(&choices) {
            match store.remember(&choices) {
                Ok(()) => {
                    remembered = choices;
                    unsaved = None;
                }
                Err(err) => {
                    warn!(error = %err, "could not save the active effect, model and camera");
                    unsaved = Some(choices);
                }
            }
        }
        if stopping {
            return;
        }
        tokio::select! {
            biased;
            () = shutdown.requested() => stopping = true,
            () = changes.changed() => {}
        }
    }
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

/// Logs changes to a followed job's state, stage and download percentage.
fn job_logger() -> impl FnMut(&ModelJobInfo) {
    let mut last_state = None;
    let mut last_percent = None;
    move |job| {
        let state = (job.state, job.stage);
        if last_state != Some(state) {
            last_state = Some(state);
            last_percent = None;
            info!(job = job.id, state = ?job.state, stage = ?job.stage, model = job.model, "model job update");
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
        | Command::SetMotionCompensation { socket, .. }
        | Command::SetStandbyAfter { socket, .. }
        | Command::SetReleaseModelAfter { socket, .. }
        | Command::Preview { socket, .. } => socket.socket.as_deref(),
    }
}

/// The path of a video to import, as the daemon needs it. The daemon runs in
/// its own working directory, so a path relative to the client's directory
/// is made absolute here.
fn video_path_for_daemon(path: &Path) -> std::io::Result<String> {
    Ok(std::path::absolute(path)?.to_string_lossy().into_owned())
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
                .import_video(&video_path_for_daemon(&path)?, !no_select)
                .await?;
            write_json_line(writer, &imported)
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
        Command::Preview {
            max_width, stage, ..
        } => write_json_line(writer, &client.get_preview(stage, Some(max_width)).await?),
        command @ (Command::RemoveVideo { .. }
        | Command::RemoveModel { .. }
        | Command::SetDownloads { .. }
        | Command::SetMotionCompensation { .. }
        | Command::SetStandbyAfter { .. }
        | Command::SetReleaseModelAfter { .. }
        | Command::CancelJob { .. }
        | Command::ResetDepth(_)
        | Command::Stop(_)
        | Command::Start(_)
        | Command::Shutdown(_)) => {
            run_acknowledged_command(&mut client, command).await?;
            writeln!(writer, "{{\"ok\":true}}")?;
            Ok(())
        }
    }
}

/// Runs a command whose only reply is an acknowledgement.
async fn run_acknowledged_command(
    client: &mut Dp2VarlinkClient,
    command: Command,
) -> Result<(), AppError> {
    match command {
        Command::RemoveVideo { name, .. } => client.remove_video(name.as_str()).await?,
        Command::RemoveModel { id, .. } => client.remove_model(id.as_str()).await?,
        Command::SetDownloads { downloads, .. } => {
            client.set_downloads_allowed(downloads.allows()).await?;
        }
        Command::SetMotionCompensation {
            motion_compensation,
            ..
        } => {
            client
                .set_motion_compensation(motion_compensation.is_on())
                .await?;
        }
        Command::SetStandbyAfter { delay, .. } => client.set_standby_after(delay).await?,
        Command::SetReleaseModelAfter { delay, .. } => {
            client.set_release_model_after(delay).await?;
        }
        Command::CancelJob { id, .. } => client.cancel_job(id.into()).await?,
        Command::ResetDepth(_) => client.reset_depth_state().await?,
        Command::Stop(_) => client.stop().await?,
        Command::Start(_) => client.start().await?,
        Command::Shutdown(_) => client.shutdown().await?,
        _ => unreachable!("run_control_command passes on only the commands above"),
    }
    Ok(())
}

/// Loads each model in a `dp2 infer` child process, as
/// `docs/inference-process.md` describes, so the daemon never loads ONNX
/// Runtime.
#[cfg(target_os = "linux")]
fn estimator_loader(args: &RunArgs, shutdown: &SourceStop) -> Arc<dyn EstimatorLoader> {
    let loader = dp2_inference::ChildEstimatorLoader::new("/proc/self/exe")
        .with_memory_max(args.inference_memory_max())
        .with_shutdown(shutdown.clone());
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
fn estimator_loader(args: &RunArgs, _shutdown: &SourceStop) -> Arc<dyn EstimatorLoader> {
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
struct PipelineInput {
    controller: Mutex<Option<PipelineController>>,
    /// Wakes subscribers from before the controller arrived, so they
    /// subscribe to the controller's frames.
    attached: ChangeNotifier,
}

impl PipelineInput {
    fn set(&self, controller: Option<PipelineController>) {
        *self
            .controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = controller;
        self.attached.notify();
    }
}

impl InputFrames for PipelineInput {
    fn latest_input(&self) -> Option<Arc<VideoFrame>> {
        self.controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()?
            .latest_input()
    }

    fn input_changes(&self) -> ChangeSubscription {
        self.controller
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or_else(|| self.attached.subscribe(), InputFrames::input_changes)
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
fn variant_support(
    args: &RunArgs,
    input: Arc<PipelineInput>,
    shutdown: &SourceStop,
) -> Option<VariantSupport> {
    Some(VariantSupport {
        allow_conversion: args.model_variants == crate::cli::ModelVariantsArg::Prepare,
        maker: Arc::new(
            dp2_inference::ChildVariantMaker::new("/proc/self/exe")
                .with_memory_limits(
                    args.inference_memory_max(),
                    args.variant_worker_memory_max(),
                )
                .with_shutdown(shutdown.clone()),
        ),
        frames: input,
    })
}

#[cfg(not(target_os = "linux"))]
fn variant_support(
    _args: &RunArgs,
    _input: Arc<PipelineInput>,
    _shutdown: &SourceStop,
) -> Option<VariantSupport> {
    None
}

/// The importer of camera frames, which decodes Motion JPEG with VA-API
/// when the decoder's thread starts.
#[cfg(target_os = "linux")]
fn frame_importer(demand: InputPreviewDemand) -> GpuImporter {
    let importer = GpuImporter::new(LazyGpuContext::shared()).with_input_preview_demand(demand);
    match dp2_vaapi::VaapiJpegDecoder::new() {
        Ok(decoder) => importer.with_jpeg_decoder(Arc::new(decoder)),
        Err(err) => {
            warn!(error = %err, "decoding Motion JPEG on the CPU");
            importer
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn frame_importer(demand: InputPreviewDemand) -> GpuImporter {
    GpuImporter::new(LazyGpuContext::shared()).with_input_preview_demand(demand)
}

async fn run_daemon(args: &RunArgs, xdg_runtime_dir: Option<&Path>) -> Result<(), AppError> {
    let (lifecycle, ready) = Lifecycle::start()?;
    let result = run_daemon_until_shutdown(args, xdg_runtime_dir, &lifecycle.shutdown, ready).await;
    lifecycle.finish()?;
    result
}

/// The daemon's tasks that follow the controller until shutdown.
struct Followers {
    /// Saves the user's choices, when there is a settings file.
    remembering: Option<JoinHandle<()>>,
    #[cfg(target_os = "linux")]
    camera_seat: JoinHandle<()>,
    /// Puts the camera on standby and releases the model.
    readers: JoinHandle<()>,
    camera_source: JoinHandle<()>,
}

impl Followers {
    /// Waits for the tasks, which end when shutdown is requested.
    async fn finished(self) -> Result<(), tokio::task::JoinError> {
        if let Some(remembering) = self.remembering {
            remembering.await?;
        }
        #[cfg(target_os = "linux")]
        self.camera_seat.await?;
        self.readers.await?;
        self.camera_source.await?;
        Ok(())
    }
}

async fn run_daemon_until_shutdown(
    args: &RunArgs,
    xdg_runtime_dir: Option<&Path>,
    shutdown: &SourceStop,
    ready: oneshot::Sender<()>,
) -> Result<(), AppError> {
    let mut args = args.clone();
    args.compiled_model_dir = args.compiled_model_dir.or_else(user_compiled_model_dir);
    let args = &args;
    LazyGpuContext::set_shared_policy(args.gpu.into());
    let loader = estimator_loader(args, shutdown);
    let fallback_socket =
        default_varlink_socket(args.varlink_socket.as_deref(), xdg_runtime_dir).ok();
    let sink_cfg = args.sink_config()?;
    let sink_dims = sink_cfg.dimensions;
    let sink_info = SinkInfo {
        name: sink_cfg.node_name.clone(),
        description: sink_cfg.node_description.clone(),
    };
    let settings = Settings::open();
    let readers = standby::Readers::default();
    let builder = controller_builder(
        args,
        &settings.saved.choices,
        sink_info.clone(),
        readers.previews.clone(),
    )?;
    let connection = PipeWireConnection::connect_with_outputs(
        args.pipewire_remote.as_deref(),
        Arc::new(frame_importer(builder.input_preview_demand())),
        output_allocator(),
    )?;
    let sink_connection = connection.clone();
    let camera_readers = readers.camera.clone();
    let mut sink = DeferredVideoSink::new(sink_info, move || {
        Ok(sink_connection.open_output_with_demand(sink_cfg.clone(), camera_readers.clone())?)
    });

    let preview_output = Arc::new(connection.clone());
    let source_manager = Arc::new(
        PipeWireSourceManager::new(connection.clone(), sink_dims).with_shutdown(shutdown.clone()),
    );

    let input = Arc::new(PipelineInput::default());
    let models = model_manager(args, &settings, loader, &input, shutdown)?;
    let controller = builder
        .sources(source_manager)
        .preview_output(preview_output)
        .output_device(sink.device())
        .models(Arc::new(models.manager))
        .end_of_stream(args.end_of_stream())
        .with_shutdown(shutdown.clone())
        .build()?;
    open_startup_source(
        &controller,
        args.startup_source(),
        &settings.saved.choices,
        controller.status().standby_after,
    )?;
    let camera_source = controller.status().source.map(|source| source.name);
    connection.set_camera_source(camera_source.clone());
    list_camera_on_standby(&controller, &mut sink);

    let source = DynamicVideoSource::new(None, controller.clone());
    let estimator = ThreadedDepth::spawn(DynamicDepthEstimator::new(None, controller.clone()))?;

    input.set(Some(controller.clone()));
    let manager_runner = tokio::spawn(
        models
            .task
            .run_until_shutdown(Arc::new(controller.clone()), shutdown.clone()),
    );
    select_startup_model(&controller, models.primary.as_ref());

    let followers = Followers {
        remembering: settings.file.map(|file| {
            tokio::spawn(remember_choices(
                controller.clone(),
                file,
                settings.saved.choices,
                shutdown.clone(),
            ))
        }),
        #[cfg(target_os = "linux")]
        camera_seat: tokio::spawn(camera_seat::monitor(controller.clone())),
        readers: standby::spawn(&controller, readers, estimator.releaser()),
        camera_source: tokio::spawn(follow_camera_source(
            controller.clone(),
            connection,
            camera_source,
        )),
    };

    let status = run_pipeline_and_serve(
        source,
        sink,
        estimator,
        SystemClock::new(),
        controller,
        VarlinkListener::SystemdOrPath(fallback_socket.as_deref(), ready),
    )
    .await;
    shutdown.request();
    let manager_result = manager_runner.await;
    input.set(None);
    followers.finished().await?;
    manager_result?;
    let status = status?;

    info!(frames = status.frames_processed, "pipeline stopped cleanly");
    Ok(())
}

async fn follow_camera_source(
    controller: PipelineController,
    connection: PipeWireConnection,
    mut source: Option<SourceName>,
) {
    let mut status = controller.subscribe_status();
    let shutdown = controller.shutdown_signal();
    loop {
        let selected = controller.status().source.map(|source| source.name);
        if selected != source {
            connection.set_camera_source(selected.clone());
            source = selected;
        }

        tokio::select! {
            () = shutdown.requested() => return,
            () = status.changed() => {}
        }
    }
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
    SystemdOrPath(Option<&'a Path>, oneshot::Sender<()>),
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
    let (done_tx, mut done_rx) = oneshot::channel();
    let pipeline_controller = controller.clone();
    let shutdown = controller.shutdown_signal();
    let worker = thread::Builder::new()
        .name("dp2-pipeline".into())
        .spawn(move || {
            let result = {
                let mut pipeline =
                    Pipeline::new(source, sink, estimator, clock, pipeline_controller.clone());
                let result = pipeline.run();
                pipeline_controller.request_shutdown();
                result
            };
            let _ = done_tx.send(result);
        })?;

    let reopener = tokio::spawn(reopen_lost_sources(controller.clone()));
    let mut pipeline_result = None;
    let (ready, listener) = match listener {
        VarlinkListener::SystemdOrPath(path, ready) => (Some(ready), Err(path)),
        VarlinkListener::Bound(listener) => (None, Ok(listener)),
    };
    let injected = ready.is_none();
    let shutdown_signal = async {
        if !shutdown.is_requested()
            && let Some(ready) = ready
        {
            let _ = ready.send(());
        }
        tokio::select! {
            () = shutdown.requested() => {}
            result = &mut done_rx => pipeline_result = Some(result),
            _ = tokio::signal::ctrl_c(), if injected => {}
        }
        shutdown.request();
    };

    let server = async {
        let result = match listener {
            Ok(listener) => serve_on_listener(listener, controller.clone(), shutdown_signal).await,
            Err(path) => {
                serve_from_systemd_or_socket(path, controller.clone(), shutdown_signal).await
            }
        };
        shutdown.request();
        result
    };
    let stop_pipeline = async {
        shutdown.requested().await;
        let controller = controller.clone();
        tokio::task::spawn_blocking(move || controller.request_shutdown()).await
    };
    let (server_result, stop_result) = tokio::join!(server, stop_pipeline);

    let result = match pipeline_result {
        Some(result) => result,
        None => done_rx.await,
    };
    let source_result = reopener.await;
    worker.join().map_err(|_| AppError::PipelinePanicked)?;
    source_result?;
    stop_result?;
    let status = result.map_err(|_| AppError::PipelinePanicked)??;
    server_result?;
    Ok(status)
}

/// Each time the list of sources changes, opens the selected source again if
/// it was lost, as when its camera is unplugged and plugged in again.
async fn reopen_lost_sources(controller: PipelineController) {
    let mut changes = controller.subscribe_sources();
    let shutdown = controller.shutdown_signal();
    loop {
        tokio::select! {
            biased;
            () = shutdown.requested() => return,
            () = changes.changed() => {}
        }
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
/// The model manager, the task that runs its jobs, and the model that the
/// daemon starts with.
struct Models {
    manager: ModelManager<HfModelSource>,
    task: ModelManagerTask<HfModelSource>,
    primary: Option<ModelId>,
}

/// Builds the model manager from the catalogue, the model cache and the
/// saved settings.
fn model_manager(
    args: &RunArgs,
    settings: &Settings,
    loader: Arc<dyn EstimatorLoader>,
    input: &Arc<PipelineInput>,
    shutdown: &SourceStop,
) -> Result<Models, AppError> {
    let default_cache = user_cache_dir();
    let cache = args.model_cache(default_cache.as_deref())?;
    let (mut catalog, primary) =
        args.model_catalog_remembering(cache.as_ref(), settings.saved.choices.model.as_ref());
    if let Some(directory) = &args.migraphx_fp16_model_dir {
        catalog = catalog.with_migraphx_fp16_directory(directory.clone());
    }
    let downloads = startup_download_policy(
        args.no_auto_download || cache.is_none(),
        settings.saved.user,
    );
    let (manager, task) = ModelManager::new(
        catalog,
        cache,
        downloads,
        settings.store(),
        loader,
        variant_support(args, Arc::clone(input), shutdown),
    );
    Ok(Models {
        manager,
        task,
        primary,
    })
}

/// Starts building the controller for the virtual camera `sink`, with the
/// built-in effects and the effect that the daemon starts with. The effects
/// and the controller count the output preview's watchers in
/// `output_previews`.
fn controller_builder(
    args: &RunArgs,
    remembered: &RememberedChoices,
    sink: SinkInfo,
    output_previews: OutputPreviewDemand,
) -> Result<dp2_core::PipelineBuilder, DepthError> {
    let motion_compensation = MotionCompensation::new(startup_motion_compensation(
        args.motion_compensation,
        remembered.motion_compensation,
    ));
    let registry = effect_registry(&GpuEffectOptions {
        preview_demand: Some(output_previews.clone()),
        motion_compensation: Some(motion_compensation.clone()),
    });
    let effect = initial_effect(args, &registry, remembered.effect.as_ref())?;
    Ok(PipelineController::builder(registry, effect, sink)
        .output_preview_demand(output_previews)
        .motion_compensation(motion_compensation)
        .standby_after(startup_delay(
            args.standby_after,
            remembered.standby_after,
            DEFAULT_STANDBY_AFTER,
        ))
        .release_model_after(startup_delay(
            args.release_model_after,
            remembered.release_model_after,
            DEFAULT_RELEASE_MODEL_AFTER,
        )))
}

/// The built-in effects, which run on the GPU where they can, with
/// `options`.
fn effect_registry(options: &GpuEffectOptions) -> EffectRegistry {
    let context = LazyGpuContext::shared();
    let options = options.clone();
    EffectRegistry::with_builtin_effects()
        .with_decorator(move |effect| GpuEffect::wrap_with(&context, &options, effect))
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use dp2_core::{
        ChangeNotifier, ChangeSubscription, Dimensions, EffectConfig, PixelFormat, SourceError,
        SourceFactory, SourceInfo, VideoDeviceDescriptor, VideoFrame, VideoSource,
        testing::{FakeClock, FakeDepthEstimator, SpyVideoSink},
    };
    use pretty_assertions::assert_eq;

    use super::*;

    fn run_args(flags: &[&str]) -> Result<RunArgs, clap::Error> {
        let cli = Cli::try_parse_from(["dp2", "run"].iter().chain(flags))?;
        let Command::Run(args) = cli.command else {
            panic!("expected run")
        };
        Ok(*args)
    }

    fn custom_effect(id: &str) -> EffectConfig {
        EffectConfig::Custom {
            id: dp2_core::EffectId::new(id),
            parameters: std::collections::BTreeMap::new(),
        }
    }

    #[rstest::rstest]
    #[case::remembered(&[], Some(EffectConfig::Passthrough), EffectConfig::Passthrough)]
    #[case::the_command_line_chooses(
        &["--effect", "passthrough"],
        Some(EffectConfig::DepthMap(dp2_core::DepthMapConfig::default())),
        EffectConfig::Passthrough
    )]
    #[case::an_effect_that_no_longer_exists(
        &[],
        Some(custom_effect("removed-effect")),
        EffectConfig::DepthMap(dp2_core::DepthMapConfig::default())
    )]
    #[case::nothing_remembered(
        &[],
        None,
        EffectConfig::DepthMap(dp2_core::DepthMapConfig::default())
    )]
    fn the_daemon_starts_with_the_remembered_effect_unless_the_command_line_chooses_one(
        #[case] flags: &[&str],
        #[case] remembered: Option<EffectConfig>,
        #[case] expected: EffectConfig,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let effect = initial_effect(
            &run_args(flags)?,
            &EffectRegistry::with_builtin_effects(),
            remembered.as_ref(),
        )?;

        assert_eq!(effect, expected);
        Ok(())
    }

    #[rstest::rstest]
    #[case::a_model_is_active(Some("b"), Some("b"))]
    #[case::no_model_is_active_yet(None, Some("a"))]
    fn the_active_effect_and_model_are_remembered(
        #[case] active_model: Option<&str>,
        #[case] expected_model: Option<&str>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )?;
        let status = PipelineStatus {
            active_model: active_model.map(|id| dp2_core::ActiveModel {
                id: ModelId::new(id),
                execution_provider: Some(dp2_core::ExecutionProvider::Cpu),
            }),
            ..controller.status()
        };
        let remembered = RememberedChoices {
            model: Some(ModelId::new("a")),
            ..RememberedChoices::default()
        };

        assert_eq!(
            choices_to_remember(&remembered, &status, |_| true),
            RememberedChoices {
                model: expected_model.map(ModelId::new),
                effect: Some(EffectConfig::Passthrough),
                source: None,
                motion_compensation: Some(false),
                camera_on: Some(true),
                standby_after: Some(IdleDelay::Never),
                release_model_after: Some(IdleDelay::Never),
            }
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_choice_made_just_before_shutdown_is_saved() -> Result<(), Box<dyn std::error::Error>>
    {
        let directory = tempfile::tempdir()?;
        let store = Arc::new(FileSettingsStore::new(
            directory.path().join("settings.toml"),
        ));
        let controller = controller_with_two_cameras()?;
        let saving = tokio::spawn(remember_choices(
            controller.clone(),
            Arc::clone(&store),
            RememberedChoices::default(),
            controller.shutdown_signal(),
        ));
        // The task saves the choices that it starts with and waits.
        tokio::task::yield_now().await;

        controller.stop();
        controller.request_shutdown();
        saving.await?;

        assert_eq!(store.load()?.choices.camera_on, Some(false));
        Ok(())
    }

    /// The daemon's exit is not the user switching the camera off, so it
    /// leaves the remembered value as it was.
    #[rstest::rstest]
    #[case::streaming(CameraState::Streaming, Some(false), Some(true))]
    #[case::on_standby(CameraState::Standby, Some(false), Some(true))]
    #[case::waiting_for_a_source(CameraState::WaitingForSource, None, Some(true))]
    #[case::switched_off(CameraState::Stopped, Some(true), Some(false))]
    #[case::exited_while_on(CameraState::Exited, Some(true), Some(true))]
    #[case::exited_while_off(CameraState::Exited, Some(false), Some(false))]
    fn whether_the_camera_is_on_is_remembered(
        #[case] state: CameraState,
        #[case] before: Option<bool>,
        #[case] expected: Option<bool>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )?;
        let status = PipelineStatus {
            state,
            ..controller.status()
        };
        let remembered = RememberedChoices {
            camera_on: before,
            ..RememberedChoices::default()
        };

        assert_eq!(
            choices_to_remember(&remembered, &status, |_| true).camera_on,
            expected
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::the_first_start(None, None, Some(10))]
    #[case::as_it_was(None, Some(IdleDelay::Never), None)]
    #[case::the_command_line_decides(
        Some(IdleDelay::from_seconds(Some(30))),
        Some(IdleDelay::Never),
        Some(30)
    )]
    fn the_command_line_decides_a_delay_before_the_saved_setting(
        #[case] requested: Option<IdleDelay>,
        #[case] remembered: Option<IdleDelay>,
        #[case] expected: Option<u64>,
    ) {
        assert_eq!(
            startup_delay(requested, remembered, DEFAULT_STANDBY_AFTER).seconds(),
            expected
        );
    }

    #[rstest::rstest]
    #[case::the_first_start(None, None, true)]
    #[case::as_it_was(None, Some(false), false)]
    #[case::the_command_line_turns_it_off(Some(MotionCompensationArg::Off), Some(true), false)]
    #[case::the_command_line_turns_it_on(Some(MotionCompensationArg::On), Some(false), true)]
    fn the_command_line_decides_motion_compensation_before_the_saved_setting(
        #[case] requested: Option<MotionCompensationArg>,
        #[case] remembered: Option<bool>,
        #[case] expected: bool,
    ) {
        assert_eq!(startup_motion_compensation(requested, remembered), expected);
    }

    #[rstest::rstest]
    #[case::a_camera(Some("cam1"), true, Some("cam1"))]
    #[case::an_imported_video(Some("video"), false, Some("cam0"))]
    #[case::no_source(None, true, Some("cam0"))]
    fn the_camera_in_use_is_remembered(
        #[case] in_use: Option<&str>,
        #[case] is_camera: bool,
        #[case] expected: Option<&str>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )?;
        let source = in_use
            .map(|name| {
                Ok::<_, Box<dyn std::error::Error>>(SourceInfo {
                    name: SourceName::new(name)?,
                    description: "A source".into(),
                })
            })
            .transpose()?;
        let status = PipelineStatus {
            source,
            ..controller.status()
        };
        let remembered = RememberedChoices {
            source: Some(SourceName::new("cam0")?),
            ..RememberedChoices::default()
        };

        let choices = choices_to_remember(&remembered, &status, |_| is_camera);

        assert_eq!(choices.source, expected.map(SourceName::new).transpose()?);
        Ok(())
    }

    /// A controller whose factory has the cameras `cam0` and `cam1`.
    fn controller_with_two_cameras() -> Result<PipelineController, Box<dyn std::error::Error>> {
        let factory = dp2_core::testing::FakeSourceFactory::new();
        factory.register_empty("cam0", "First camera");
        factory.register_empty("cam1", "Second camera");
        Ok(PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )
        .sources(Arc::new(factory))
        .build()?)
    }

    #[rstest::rstest]
    #[case::idle_selects_the_remembered_camera_and_stays_off(
        StartupSource::Idle,
        Some("cam1"),
        Some(false),
        IdleDelay::After(Duration::from_secs(10)),
        (CameraState::Stopped, Some("cam1"))
    )]
    #[case::idle_with_settings_from_before_the_camera_was_remembered(
        StartupSource::Idle,
        Some("cam1"),
        None,
        IdleDelay::After(Duration::from_secs(10)),
        (CameraState::Stopped, Some("cam1"))
    )]
    #[case::idle_puts_a_camera_that_was_on_on_standby(
        StartupSource::Idle,
        Some("cam1"),
        Some(true),
        IdleDelay::After(Duration::from_secs(10)),
        (CameraState::Standby, Some("cam1"))
    )]
    #[case::idle_without_standby_leaves_a_camera_that_was_on_switched_off(
        StartupSource::Idle,
        Some("cam1"),
        Some(true),
        IdleDelay::Never,
        (CameraState::Stopped, Some("cam1"))
    )]
    #[case::idle_without_a_remembered_camera(
        StartupSource::Idle,
        None,
        Some(true),
        IdleDelay::After(Duration::from_secs(10)),
        (CameraState::WaitingForSource, None)
    )]
    #[case::the_remembered_camera_opens_in_place_of_the_default(
        StartupSource::Default,
        Some("cam1"),
        Some(false),
        IdleDelay::After(Duration::from_secs(10)),
        (CameraState::WaitingForSource, Some("cam1"))
    )]
    #[case::a_remembered_camera_that_has_gone_gives_the_default(
        StartupSource::Default,
        Some("unplugged"),
        None,
        IdleDelay::After(Duration::from_secs(10)),
        (CameraState::WaitingForSource, Some("cam0"))
    )]
    fn the_daemon_starts_with_the_remembered_camera(
        #[case] startup: StartupSource,
        #[case] source: Option<&str>,
        #[case] camera_on: Option<bool>,
        #[case] standby_after: IdleDelay,
        #[case] expected: (CameraState, Option<&str>),
    ) -> Result<(), Box<dyn std::error::Error>> {
        let controller = controller_with_two_cameras()?;
        let remembered = RememberedChoices {
            source: source.map(SourceName::new).transpose()?,
            camera_on,
            ..RememberedChoices::default()
        };

        open_startup_source(&controller, startup, &remembered, standby_after)?;

        let status = controller.status();
        assert_eq!(
            (status.state, status.source.map(|source| source.name)),
            (expected.0, expected.1.map(SourceName::new).transpose()?)
        );
        Ok(())
    }

    #[test]
    fn the_daemon_receives_an_absolute_video_path() -> Result<(), Box<dyn std::error::Error>> {
        let directory = std::env::current_dir()?;

        let sent = [
            video_path_for_daemon(Path::new("clips/clip.webm"))?,
            video_path_for_daemon(Path::new("/videos/clip.webm"))?,
        ];

        assert_eq!(
            sent,
            [
                directory
                    .join("clips/clip.webm")
                    .to_string_lossy()
                    .into_owned(),
                "/videos/clip.webm".to_owned(),
            ]
        );
        Ok(())
    }

    #[test]
    fn a_refresh_that_kept_a_cached_copy_is_incomplete() {
        let job = ModelJobInfo {
            id: 3,
            kind: dp2_varlink::JobKindInfo::RefreshModels,
            model: None,
            state: dp2_varlink::JobStateInfo::Finished,
            stage: None,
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
            stage: None,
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

    struct PendingImport {
        started: Mutex<Option<oneshot::Sender<()>>>,
        stopped: Mutex<Option<oneshot::Sender<bool>>>,
        shutdown: SourceStop,
    }

    impl SourceFactory for PendingImport {
        fn list_sources(&self) -> Result<Vec<VideoDeviceDescriptor>, SourceError> {
            Ok(Vec::new())
        }

        fn subscribe(&self) -> ChangeSubscription {
            ChangeNotifier::new().subscribe()
        }

        fn open_source(
            &self,
            _: &SourceTarget,
            _: SourceStop,
        ) -> Result<Box<dyn VideoSource>, SourceError> {
            Err(SourceError::NoDefaultSource)
        }

        fn import_video(&self, _: &Path) -> Result<VideoDeviceDescriptor, SourceError> {
            let (wake, requested) = mpsc::channel();
            let _registration = self.shutdown.register(move || {
                let _ = wake.send(());
            });
            if let Some(started) = self.started.lock().expect("import start signal").take() {
                let _ = started.send(());
            }
            let cancelled = requested.recv_timeout(Duration::from_secs(2)).is_ok();
            if let Some(stopped) = self.stopped.lock().expect("import stop signal").take() {
                let _ = stopped.send(cancelled);
            }
            Err(SourceError::Disconnected)
        }

        fn remove_video(&self, _: &SourceName) -> Result<(), SourceError> {
            Err(SourceError::NotConfigured)
        }
    }

    #[tokio::test]
    async fn varlink_shutdown_cancels_an_import_on_another_connection()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dp2-import-test.sock");
        let sink = SpyVideoSink::new("dp2-depth", "Depth Camera");
        let shutdown = SourceStop::new();
        let (started, importing) = oneshot::channel();
        let (stopped, cancelled) = oneshot::channel();
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )
        .with_shutdown(shutdown.clone())
        .sources(Arc::new(PendingImport {
            started: Mutex::new(Some(started)),
            stopped: Mutex::new(Some(stopped)),
            shutdown,
        }))
        .build()?;
        let daemon = run_pipeline_with_varlink(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::horizontal_gradient(1.0, 4.0, 500.0),
            FakeClock::with_step(Duration::from_millis(2)),
            controller,
            StdUnixListener::bind(&path)?,
        );
        let (status, did_cancel, requested, imported) =
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(
                    daemon,
                    cancelled,
                    async {
                        importing.await?;
                        Dp2VarlinkClient::connect(&path).await?.shutdown().await?;
                        Ok::<(), Box<dyn std::error::Error>>(())
                    },
                    async {
                        Dp2VarlinkClient::connect(&path)
                            .await?
                            .import_video("video.webm", true)
                            .await
                    }
                )
            })
            .await?;

        requested?;
        assert_eq!(
            (status?.state, did_cancel?),
            (dp2_core::CameraState::Exited, true)
        );
        assert_matches::assert_matches!(
            imported,
            Err(dp2_varlink::VarlinkError::Service(
                dp2_varlink::Dp2ServiceError::SourceFailed { .. }
            ) | dp2_varlink::VarlinkError::Transport(_))
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::status("WatchStatus")]
    #[case::preview("WatchPreview")]
    #[tokio::test]
    async fn shutdown_acknowledges_the_request_and_closes_open_streams(
        #[case] method: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dp2-shutdown-test.sock");
        let sink = SpyVideoSink::new("dp2-depth", "Depth Camera");
        let controller = PipelineController::new(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            sink.info(),
        )?;
        let daemon = run_pipeline_with_varlink(
            DynamicVideoSource::new(None, controller.clone()),
            sink,
            FakeDepthEstimator::horizontal_gradient(1.0, 4.0, 500.0),
            FakeClock::with_step(Duration::from_millis(2)),
            controller,
            StdUnixListener::bind(&path)?,
        );
        let driver = async {
            use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};

            let mut watch =
                tokio::io::BufReader::new(tokio::net::UnixStream::connect(&path).await?);
            let mut call = serde_json::to_vec(&serde_json::json!({
                "method": format!("uk.org.orangesquash.dp2.{method}"),
                "more": true,
            }))?;
            call.push(0);
            watch.get_mut().write_all(&call).await?;
            let mut reply = Vec::new();
            watch.read_until(0, &mut reply).await?;
            let reply: serde_json::Value = serde_json::from_slice(&reply[..reply.len() - 1])?;
            assert_eq!(reply["continues"], true);

            let mut client = Dp2VarlinkClient::connect(&path).await?;
            client.shutdown().await?;
            watch.read_to_end(&mut Vec::new()).await?;
            Ok::<(), Box<dyn std::error::Error>>(())
        };

        let (status, requested) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(daemon, driver)
        })
        .await?;
        requested?;
        assert_eq!(status?.state, dp2_core::CameraState::Exited);
        Ok(())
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
