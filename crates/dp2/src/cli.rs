// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    num::NonZeroU32,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::Duration,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use dp2_core::{
    Colormap, DepthError, DepthMapConfig, DepthRange, Dimensions, EffectConfig, EffectId,
    EndOfStream, FrameRate, JobId, ModelId, PixelFormat, PreviewStage, PreviewWidth, SourceName,
};
use dp2_depth::{
    DEFAULT_FOV_DEGREES, DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy,
    HUGGING_FACE_ENDPOINT, HfModelSource, ModelCache, ModelCatalog, OsStagingStorage, RemoteError,
    StateMemory, Url, builtin_model_specs,
};
use dp2_gpu::GpuPolicy;
#[cfg(target_os = "linux")]
use dp2_inference::ChildMemoryMax;
use dp2_pipewire::{PipeWireSinkConfig, PipeWireSourceConfig};
use dp2_varlink::INTERFACE_NAME;

use crate::AppError;

/// PipeWire virtual camera daemon powered by Depth Pro 2 and Varlink.
#[derive(Debug, Clone, PartialEq, Parser)]
#[command(name = "dp2", version, about)]
pub struct Cli {
    /// Operation to perform.
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level `dp2` subcommands.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum Command {
    /// Start the PipeWire capture, Depth Pro 2 inference, and virtual camera
    /// daemon.
    Run(Box<RunArgs>),
    /// Serve the depth model to the daemon that started this process, on the
    /// socket that it passed in `LISTEN_FDS`. Only the daemon runs this.
    #[command(hide = true)]
    Infer,
    /// Query status from a running daemon over Varlink.
    Status(SocketArgs),
    /// List registered effects on a running daemon over Varlink.
    ListEffects(SocketArgs),
    /// Show the currently active effect configuration over Varlink.
    GetEffect(SocketArgs),
    /// Hot-swap the active effect at runtime over Varlink.
    SetEffect {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Target effect and parameters.
        #[command(subcommand)]
        effect: SetEffectCommand,
    },
    /// List discovered PipeWire video sources and imported looping videos.
    ListSources(SocketArgs),
    /// Switch the active PipeWire video source at runtime.
    SetSource {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Target PipeWire node name (omit to select the default camera).
        name: Option<SourceName>,
    },
    /// Import a video file as a looping PipeWire camera device.
    ImportVideo {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Path to the video file to decode and loop.
        path: PathBuf,
        /// Keep the current active source instead of switching immediately.
        #[arg(long, default_value_t = false)]
        no_select: bool,
    },
    /// Remove a previously imported looping video device.
    RemoveVideo {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// PipeWire node name of the imported video device.
        name: SourceName,
    },
    /// List configured Depth Pro 2 model variants.
    ListModels(SocketArgs),
    /// Switch the active Depth Pro 2 model, downloading it first if it is not
    /// cached, and wait for the job to finish.
    SetModel {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Model identifier from `dp2 list-models`.
        id: ModelId,
    },
    /// Refresh cached Depth Pro 2 models from Hugging Face and wait for the
    /// job to finish. A model whose refresh fails keeps its cached copy.
    RefreshModels(SocketArgs),
    /// List unfinished model jobs on a running daemon.
    ListJobs(SocketArgs),
    /// Follow an unfinished model job until it finishes, for example one
    /// started from the GNOME extension or by an interrupted `set-model`.
    WatchJob {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Job identifier from `dp2 list-jobs`.
        id: JobId,
    },
    /// Allow or forbid model downloads in a running daemon. The daemon saves
    /// the choice.
    SetDownloads {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Whether downloads are allowed.
        downloads: DownloadsArg,
    },
    /// Turn motion compensation on or off in a running daemon: whether
    /// effects move each depth map to the frame that they apply it to. The
    /// daemon saves the choice.
    SetMotionCompensation {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Whether effects move depth maps.
        motion_compensation: MotionCompensationArg,
    },
    /// Remove a downloaded model from the model cache of a running daemon.
    RemoveModel {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Model identifier from `dp2 list-models`.
        id: ModelId,
    },
    /// Cancel an unfinished model job.
    CancelJob {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Job identifier from `dp2 list-jobs`.
        id: JobId,
    },
    /// Download a Depth Pro 2 model without switching to it, and wait for the
    /// job to finish. The model becomes active only if no model is active.
    DownloadModel {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Model identifier from `dp2 list-models`.
        id: ModelId,
    },
    /// Fetch a downsampled RGBA8 preview frame (JSON with base64 payload).
    Preview {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Maximum preview width in pixels.
        #[arg(long, default_value_t = PreviewWidth::DEFAULT)]
        max_width: PreviewWidth,
        /// The point in the pipeline to show.
        #[arg(long, value_enum, default_value_t = PreviewStage::Output)]
        stage: PreviewStage,
    },
    /// Reset Depth Pro 2 temporal streaming state over Varlink.
    ResetDepth(SocketArgs),
    /// Stop the camera: release the input source and close the virtual
    /// camera, keeping the daemon running.
    Stop(SocketArgs),
    /// Start a stopped camera, opening the selected source again.
    Start(SocketArgs),
    /// Start the daemon if the camera was switched on when the daemon last
    /// ran. The camera then starts on standby: applications list it, and
    /// the webcam stays closed until one of them reads it.
    /// `dp2-resume.service` runs this command at login.
    Resume(SocketArgs),
    /// Request clean shutdown of a running daemon over Varlink.
    Shutdown(SocketArgs),
}

/// Shared Varlink socket path option for control subcommands.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct SocketArgs {
    /// Path to the daemon's Varlink Unix socket.
    #[arg(long, env = "DP2_VARLINK_SOCKET")]
    pub socket: Option<PathBuf>,
}

/// Configuration flags for `dp2 run`.
#[derive(Debug, Clone, PartialEq, Args)]
#[command(group(
    clap::ArgGroup::new("focal_length_source")
        .args(["focal_model", "focal_length_px", "fov_degrees"])
        .multiple(false)
))]
pub struct RunArgs {
    /// Target PipeWire video node name, serial, or object ID.
    #[arg(long)]
    pub source: Option<SourceName>,

    /// Open no source at start-up, and wait for one to be selected over
    /// Varlink.
    #[arg(long, default_value_t = false, conflicts_with = "source")]
    pub idle: bool,

    /// PipeWire `node.name` for the virtual camera output device.
    #[arg(long, default_value = "dp2-depth")]
    pub sink_name: String,

    /// Human-readable PipeWire `node.description` for the virtual camera output
    /// device.
    #[arg(long, default_value = "Depth Pro 2 Camera")]
    pub sink_description: String,

    /// Output virtual camera frame width in pixels.
    #[arg(long, default_value_t = 640)]
    pub width: u32,

    /// Output virtual camera frame height in pixels.
    #[arg(long, default_value_t = 480)]
    pub height: u32,

    /// Output virtual camera nominal framerate in frames per second.
    #[arg(long, default_value_t = NonZeroU32::new(30).expect("30 is not zero"))]
    pub framerate: NonZeroU32,

    /// Output virtual camera pixel format.
    #[arg(long, value_enum, default_value_t = PixelFormatArg::Rgba)]
    pub format: PixelFormatArg,

    /// Optional PipeWire remote socket name (for example an isolated test
    /// daemon).
    #[arg(long, env = "PIPEWIRE_REMOTE")]
    pub pipewire_remote: Option<String>,

    /// Path to the primary Depth Pro 2 ONNX model file.
    #[arg(long, env = "DP2_MODEL_PATH")]
    pub model: Option<PathBuf>,

    /// Optional directory scanned for Depth Pro 2 `*.onnx` models for runtime
    /// model-size switching.
    #[arg(long, env = "DP2_MODEL_DIR")]
    pub model_dir: Option<PathBuf>,

    /// Writable directory used to cache automatically downloaded Depth Pro 2
    /// models. Defaults to `$XDG_CACHE_HOME/dp2/models`.
    #[arg(long, env = "DP2_CACHE_DIR")]
    pub cache_dir: Option<PathBuf>,

    /// Writable directory where execution providers keep the models that they
    /// compile, so a model compiles once rather than at every load. Defaults
    /// to `$XDG_CACHE_HOME/dp2/compiled`.
    #[arg(long, env = "DP2_COMPILED_MODEL_DIR")]
    pub compiled_model_dir: Option<PathBuf>,

    /// Override both child memory limits unless a specific limit is set.
    #[cfg(target_os = "linux")]
    #[arg(long)]
    child_memory_max: Option<ChildMemoryMax>,

    /// Memory limit per inference child under systemd (11 GiB by default).
    /// Accepts bytes, a binary unit such as 8G, or infinity.
    #[cfg(target_os = "linux")]
    #[arg(long)]
    inference_memory_max: Option<ChildMemoryMax>,

    /// Memory limit per model-variant worker under systemd (15 GiB by default).
    /// Accepts bytes, a binary unit such as 8G, or infinity.
    #[cfg(target_os = "linux")]
    #[arg(long)]
    variant_worker_memory_max: Option<ChildMemoryMax>,

    /// Disable downloading and refreshing Depth Pro 2 models, and stop clients
    /// from turning downloads on. Models already in the cache directory remain
    /// selectable and can be removed.
    #[arg(long, default_value_t = false)]
    pub no_auto_download: bool,

    /// Whether an effect on the GPU moves each depth map by the motion
    /// between the frame that the map describes and the frame that it is
    /// applied to, so depth follows a moving subject between two maps.
    /// Without this option, the daemon starts with the setting that was in
    /// use before, and with motion compensation on the first time.
    #[arg(long, value_enum)]
    pub motion_compensation: Option<MotionCompensationArg>,

    /// How many seconds the camera stays on while no application and no
    /// preview reads its video. After that the camera goes on standby: it
    /// releases the input and stops estimating depth, stays listed for
    /// applications, and starts again when one reads it. `never` keeps the
    /// camera on.
    #[arg(
        long,
        env = "DP2_STANDBY_AFTER",
        value_name = "SECONDS|never",
        default_value = "10"
    )]
    pub standby_after: IdleDelay,

    /// How many seconds the depth model stays loaded while the camera
    /// publishes no frames, because it is on standby, switched off, or has
    /// no input. After that the daemon stops the process that runs the
    /// model, and the next frame starts it again. `never` keeps the model
    /// loaded.
    #[arg(
        long,
        env = "DP2_RELEASE_MODEL_AFTER",
        value_name = "SECONDS|never",
        default_value = "300"
    )]
    pub release_model_after: IdleDelay,

    /// Base URL of the Hugging Face Hub or a compatible mirror, used for
    /// model downloads.
    #[arg(long, env = "DP2_HUB_ENDPOINT", default_value = HUGGING_FACE_ENDPOINT)]
    pub hub_endpoint: Url,

    /// Additional selectable model entries in `ID=PATH` format.
    #[arg(long = "extra-model")]
    pub extra_models: Vec<ExtraModel>,

    /// Optional path to the Depth Pro 2 focal-length estimator ONNX model.
    #[arg(long, env = "DP2_FOCAL_MODEL_PATH")]
    pub focal_model: Option<PathBuf>,

    /// Known horizontal focal length in pixels for the input camera.
    #[arg(long)]
    pub focal_length_px: Option<f32>,

    /// Assumed horizontal field of view in degrees when neither focal length
    /// nor focal model is set.
    #[arg(long, default_value_t = DEFAULT_FOV_DEGREES)]
    pub fov_degrees: f32,

    /// Path to the ONNX Runtime shared library (`libonnxruntime.so`).
    #[arg(long, env = "ORT_DYLIB_PATH")]
    pub ort_dylib: Option<PathBuf>,

    /// Optional ONNX Runtime intra-op thread count.
    #[arg(long)]
    pub ort_threads: Option<usize>,

    /// Hardware execution provider preference (`auto`, `cuda`, `migraphx`,
    /// `openvino`, `webgpu`, `coreml`, or `cpu`).
    #[arg(long, env = "DP2_EXECUTION_PROVIDER", default_value_t = ExecutionProviderPreference::Auto)]
    pub execution_provider: ExecutionProviderPreference,

    /// An ONNX Runtime execution provider plugin library to register, such
    /// as `libonnxruntime_providers_webgpu.so`. Use `migraphx-ep=PATH` to
    /// register a `MIGraphX` library at any path. The option can be repeated,
    /// and the environment variable takes entries separated by colons. dp2
    /// also registers the plugins that it knows when they are in the same
    /// directory as the ONNX Runtime library.
    #[arg(
        long = "provider-library",
        env = "DP2_PROVIDER_LIBRARIES",
        value_delimiter = ':'
    )]
    pub provider_libraries: Vec<PathBuf>,

    /// Which Vulkan devices process frames.
    #[arg(long, value_enum, default_value_t = GpuArg::Hardware)]
    pub gpu: GpuArg,

    /// Path where the Varlink control Unix socket will be bound when not
    /// inherited from systemd socket activation (`LISTEN_FDS`).
    #[arg(long, env = "DP2_VARLINK_SOCKET")]
    pub varlink_socket: Option<PathBuf>,

    /// Initial frame effect active at start-up. Without any effect option,
    /// the daemon starts with the effect that was active when it last ran,
    /// and otherwise with the depth map.
    #[arg(long, value_enum)]
    pub effect: Option<EffectPresetArg>,

    /// Initial colour palette when `--effect depth-map` is selected
    /// [default: turbo].
    #[arg(long, value_enum)]
    pub colormap: Option<Colormap>,

    /// Fixed depth bounds for the depth map.
    #[command(flatten)]
    pub depth_range: DepthRangeArgs,

    /// Reverse near and far depth colours.
    #[arg(long, default_value_t = false)]
    pub invert_depth: bool,
}

impl RunArgs {
    #[cfg(target_os = "linux")]
    pub(crate) fn inference_memory_max(&self) -> ChildMemoryMax {
        self.inference_memory_max
            .or(self.child_memory_max)
            .unwrap_or(ChildMemoryMax::INFERENCE)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn variant_worker_memory_max(&self) -> ChildMemoryMax {
        self.variant_worker_memory_max
            .or(self.child_memory_max)
            .unwrap_or(ChildMemoryMax::VARIANT_WORKER)
    }

    /// Builds the [`PipeWireSourceConfig`] corresponding to these CLI flags.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_core::SourceTarget;
    ///
    /// let cli = Cli::try_parse_from(["dp2", "run", "--model", "m.onnx", "--source", "cam0"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// assert_eq!(
    ///     args.source_config().target,
    ///     SourceTarget::named("cam0").expect("a test source has a name")
    /// );
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn source_config(&self) -> PipeWireSourceConfig {
        PipeWireSourceConfig::new(self.source.clone().into())
    }

    /// Builds the validated [`PipeWireSinkConfig`] corresponding to these CLI
    /// flags.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Frame`] if `width` or `height` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    ///
    /// let cli = Cli::try_parse_from([
    ///     "dp2", "run", "--model", "m.onnx", "--width", "320", "--height", "240",
    /// ])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// let cfg = args.sink_config()?;
    /// assert_eq!(cfg.dimensions.width(), 320);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sink_config(&self) -> Result<PipeWireSinkConfig, AppError> {
        let dimensions = Dimensions::new(self.width, self.height)?;
        let mut cfg = PipeWireSinkConfig::new(
            self.sink_name.clone(),
            self.sink_description.clone(),
            dimensions,
        );
        cfg.format = self.format.into();
        cfg.framerate = FrameRate::whole(self.framerate);
        Ok(cfg)
    }

    /// Builds the focal-length policy configured by these CLI flags.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_depth::FocalLengthPolicy;
    ///
    /// let cli = Cli::try_parse_from(["dp2", "run", "--focal-length-px", "525.0"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// assert_eq!(args.focal_policy(), FocalLengthPolicy::FixedPx(525.0));
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn focal_policy(&self) -> FocalLengthPolicy {
        if let Some(f_px) = self.focal_length_px {
            FocalLengthPolicy::FixedPx(f_px)
        } else if let Some(ref focal_model) = self.focal_model {
            FocalLengthPolicy::EstimateWithModel(focal_model.clone())
        } else {
            FocalLengthPolicy::HorizontalFovDegrees(self.fov_degrees)
        }
    }

    /// Builds the ONNX Runtime settings that every model loads with. The
    /// catalogue replaces `model_path` with each model's file.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_depth::FocalLengthPolicy;
    ///
    /// let cli = Cli::try_parse_from(["dp2", "run", "--focal-length-px", "525.0"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// assert_eq!(
    ///     args.depth_template().focal_length,
    ///     FocalLengthPolicy::FixedPx(525.0)
    /// );
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn depth_template(&self) -> DepthPro2Config {
        DepthPro2Config {
            model_path: PathBuf::new(),
            ort_dylib_path: self.ort_dylib.clone(),
            focal_length: self.focal_policy(),
            intra_threads: self.ort_threads,
            execution_provider: self.execution_provider,
            provider_libraries: self.provider_libraries.clone(),
            compiled_model_dir: self.compiled_model_dir.clone(),
            gpu_address: None,
            excluded_providers: Vec::new(),
            state_memory: StateMemory::default(),
        }
    }

    /// Returns the source to open at start-up, from `--source` and `--idle`.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command, StartupSource};
    /// use dp2_core::SourceName;
    ///
    /// let source = |args: &[&str]| -> Result<StartupSource, clap::Error> {
    ///     let Command::Run(run) = Cli::try_parse_from(args)?.command else {
    ///         panic!("expected run")
    ///     };
    ///     Ok(run.startup_source())
    /// };
    /// assert_eq!(source(&["dp2", "run"])?, StartupSource::Default);
    /// assert_eq!(source(&["dp2", "run", "--idle"])?, StartupSource::Idle);
    /// assert_eq!(
    ///     source(&["dp2", "run", "--source", "cam0"])?,
    ///     StartupSource::Named(SourceName::new("cam0").expect("a test source has a name"))
    /// );
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn startup_source(&self) -> StartupSource {
        match (&self.source, self.idle) {
            (Some(name), _) => StartupSource::Named(name.clone()),
            (None, true) => StartupSource::Idle,
            (None, false) => StartupSource::Default,
        }
    }

    /// Returns what the pipeline does when its source ends. A daemon that
    /// started with a named source exits with it. Otherwise it waits for
    /// another source.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_core::EndOfStream;
    ///
    /// let Command::Run(run) = Cli::try_parse_from(["dp2", "run", "--source", "cam0"])?.command else {
    ///     panic!("expected run")
    /// };
    /// assert_eq!(run.end_of_stream(), EndOfStream::Exit);
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn end_of_stream(&self) -> EndOfStream {
        match self.startup_source() {
            StartupSource::Named(_) => EndOfStream::Exit,
            StartupSource::Idle | StartupSource::Default => EndOfStream::WaitForSource,
        }
    }

    /// Builds the [`ModelCatalog`] of the `--model-dir`, `--model` and
    /// `--extra-model` files, and returns it with the id of the `--model`
    /// entry.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_core::ModelId;
    ///
    /// let cli = Cli::try_parse_from([
    ///     "dp2",
    ///     "run",
    ///     "--model",
    ///     "models/depthpro2-s-stream4.onnx",
    ///     "--extra-model",
    ///     "b=models/depthpro2-b-stream4.onnx",
    /// ])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// let (catalog, primary) = args.model_catalog();
    /// assert_eq!(primary, Some(ModelId::new("s-stream4")));
    /// assert_eq!(catalog.entries().len(), 2);
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn model_catalog(&self) -> (ModelCatalog, Option<ModelId>) {
        let mut catalog = ModelCatalog::new(self.depth_template());
        if let Some(dir) = self.model_dir.as_deref() {
            catalog = catalog.with_directory(dir);
        }
        let primary_id = self
            .model
            .clone()
            .map(|path| catalog.register_file(None, path));
        for extra in &self.extra_models {
            catalog.register_file(Some(extra.id.clone()), extra.path.clone());
        }
        (catalog, primary_id)
    }

    /// Opens the model cache in `--cache-dir`, or in `default_cache_dir` when
    /// the flag is absent. Returns `None` when neither is set.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError`] if the HTTP client for Hugging Face cannot be
    /// built.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cli = Cli::try_parse_from(["dp2", "run"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// let cache = args
    ///     .model_cache(Some(dir.path()))?
    ///     .expect("cache directory given");
    /// assert_eq!(cache.cache_dir(), dir.path());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn model_cache(
        &self,
        default_cache_dir: Option<&Path>,
    ) -> Result<Option<ModelCache<HfModelSource>>, RemoteError> {
        let Some(cache_dir) = self.cache_dir.as_deref().or(default_cache_dir) else {
            return Ok(None);
        };
        Ok(Some(ModelCache::new(
            cache_dir,
            builtin_model_specs(),
            HfModelSource::with_endpoint(&self.hub_endpoint)?,
            Arc::new(OsStagingStorage),
        )))
    }

    /// Builds the catalogue from [`RunArgs::model_catalog`] and the built-in
    /// models of `cache`, and returns it with the initial model's id: the
    /// `--model` entry, or else the first model whose file is on disk.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cli = Cli::try_parse_from(["dp2", "run"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// let cache = args.model_cache(Some(dir.path()))?;
    /// let (catalog, primary) = args.model_catalog_with_cache(cache.as_ref());
    /// assert_eq!((catalog.entries().len(), primary), (4, None));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn model_catalog_with_cache<S>(
        &self,
        cache: Option<&ModelCache<S>>,
    ) -> (ModelCatalog, Option<ModelId>) {
        self.model_catalog_remembering(cache, None)
    }

    /// Builds the catalogue as [`RunArgs::model_catalog_with_cache`] does.
    /// When `--model` gives no primary model, the primary model is
    /// `remembered`, the model that was active when the daemon last ran, if
    /// the catalogue still has it, and otherwise the first local model.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_core::ModelId;
    ///
    /// let dir = tempfile::tempdir()?;
    /// let cli = Cli::try_parse_from(["dp2", "run"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// let cache = args.model_cache(Some(dir.path()))?;
    /// let remembered = ModelId::new("b");
    /// let (_, primary) = args.model_catalog_remembering(cache.as_ref(), Some(&remembered));
    /// assert_eq!(primary, Some(remembered));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn model_catalog_remembering<S>(
        &self,
        cache: Option<&ModelCache<S>>,
        remembered: Option<&ModelId>,
    ) -> (ModelCatalog, Option<ModelId>) {
        let (mut catalog, primary_id) = self.model_catalog();
        if let Some(cache) = cache {
            catalog = catalog.with_cached_models(cache);
        }
        let primary_id = primary_id
            .or_else(|| remembered.filter(|id| catalog.get(id).is_some()).cloned())
            .or_else(|| catalog.first_local_id(cache));
        (catalog, primary_id)
    }

    /// Builds the initial [`EffectConfig`] selected by these CLI flags.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::InvalidRange`] if the depth bounds do not form a
    /// valid range.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_core::EffectConfig;
    ///
    /// let cli = Cli::try_parse_from(["dp2", "run", "--model", "m.onnx", "--effect", "passthrough"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// assert_eq!(args.initial_effect()?, EffectConfig::Passthrough);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn initial_effect(&self) -> Result<EffectConfig, DepthError> {
        Ok(match self.effect.unwrap_or(EffectPresetArg::DepthMap) {
            EffectPresetArg::DepthMap => EffectConfig::DepthMap(DepthMapConfig {
                colormap: self.colormap.unwrap_or(Colormap::Turbo),
                range: self.depth_range.range()?,
                invert: self.invert_depth,
            }),
            EffectPresetArg::Passthrough => EffectConfig::Passthrough,
        })
    }

    /// Whether these flags choose the initial effect. When they do not, the
    /// daemon starts with the effect that was active when it last ran.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    ///
    /// let cli = Cli::try_parse_from(["dp2", "run", "--colormap", "viridis"])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// assert!(args.chooses_effect());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub const fn chooses_effect(&self) -> bool {
        self.effect.is_some()
            || self.colormap.is_some()
            || self.invert_depth
            || self.depth_range.is_given()
    }
}

/// Whether `dp2 set-downloads` allows model downloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DownloadsArg {
    /// Allow downloads.
    On,
    /// Forbid downloads.
    Off,
}

impl DownloadsArg {
    /// Whether this value allows downloads.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2::DownloadsArg;
    ///
    /// assert!(DownloadsArg::On.allows());
    /// assert!(!DownloadsArg::Off.allows());
    /// ```
    #[must_use]
    pub const fn allows(self) -> bool {
        matches!(self, Self::On)
    }
}

/// CLI selector for motion-compensated depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MotionCompensationArg {
    /// Move each depth map to the frame that it is applied to.
    On,
    /// Apply each depth map as the model returned it.
    Off,
}

impl MotionCompensationArg {
    /// Whether this value turns motion compensation on.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2::MotionCompensationArg;
    ///
    /// assert!(MotionCompensationArg::On.is_on());
    /// assert!(!MotionCompensationArg::Off.is_on());
    /// ```
    #[must_use]
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }
}

/// CLI selector for the Vulkan devices that process frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum GpuArg {
    /// Only a hardware GPU; machines without one use the CPU.
    Hardware,
    /// Any Vulkan device, including a CPU implementation such as lavapipe.
    Any,
    /// No GPU; frames are processed on the CPU.
    Off,
}

impl From<GpuArg> for GpuPolicy {
    fn from(value: GpuArg) -> Self {
        match value {
            GpuArg::Hardware => Self::Hardware,
            GpuArg::Any => Self::Any,
            GpuArg::Off => Self::Off,
        }
    }
}

/// CLI selector for the initial built-in effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EffectPresetArg {
    /// Depth-map visualiser.
    DepthMap,
    /// Unmodified passthrough.
    Passthrough,
}

/// CLI pixel format selector for the virtual camera sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PixelFormatArg {
    /// 32-bit RGBA.
    Rgba,
    /// 32-bit BGRA.
    Bgra,
    /// 24-bit RGB.
    Rgb,
    /// 24-bit BGR.
    Bgr,
}

impl From<PixelFormatArg> for PixelFormat {
    fn from(value: PixelFormatArg) -> Self {
        match value {
            PixelFormatArg::Rgba => Self::Rgba8,
            PixelFormatArg::Bgra => Self::Bgra8,
            PixelFormatArg::Rgb => Self::Rgb8,
            PixelFormatArg::Bgr => Self::Bgr8,
        }
    }
}

/// Subcommands under `dp2 set-effect`.
#[derive(Debug, Clone, PartialEq, Subcommand)]
pub enum SetEffectCommand {
    /// Switch to the depth-map visualiser effect.
    DepthMap(DepthMapEffectArgs),
    /// Switch to unmodified passthrough (skips depth inference).
    Passthrough,
    /// Switch to a custom registered effect by identifier and `KEY=VALUE`
    /// parameters.
    Custom(CustomEffectArgs),
}

impl SetEffectCommand {
    /// Converts the parsed subcommand into an [`EffectConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::InvalidRange`] if the depth bounds do not form a
    /// valid range.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_core::{Colormap, DepthMapConfig, DepthRange, EffectConfig};
    ///
    /// let cli = Cli::try_parse_from([
    ///     "dp2",
    ///     "set-effect",
    ///     "depth-map",
    ///     "--colormap",
    ///     "magma",
    ///     "--min-depth",
    ///     "0.5",
    ///     "--max-depth",
    ///     "5",
    /// ])?;
    /// let Command::SetEffect { effect, .. } = cli.command else {
    ///     panic!("expected set-effect")
    /// };
    /// assert_eq!(
    ///     effect.into_effect_config()?,
    ///     EffectConfig::DepthMap(DepthMapConfig {
    ///         colormap: Colormap::Magma,
    ///         range: Some(DepthRange::new(0.5, 5.0)?),
    ///         invert: false,
    ///     })
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn into_effect_config(self) -> Result<EffectConfig, DepthError> {
        Ok(match self {
            Self::DepthMap(args) => EffectConfig::DepthMap(DepthMapConfig {
                colormap: args.colormap,
                range: args.depth_range.range()?,
                invert: args.invert,
            }),
            Self::Passthrough => EffectConfig::Passthrough,
            Self::Custom(args) => EffectConfig::Custom {
                id: EffectId::new(args.id),
                parameters: args.param.into_iter().collect::<BTreeMap<_, _>>(),
            },
        })
    }
}

/// Arguments for `dp2 set-effect depth-map`.
#[derive(Debug, Clone, PartialEq, Args)]
pub struct DepthMapEffectArgs {
    /// Colour palette to apply.
    #[arg(long, value_enum, default_value_t = Colormap::Turbo)]
    pub colormap: Colormap,
    /// Fixed depth bounds.
    #[command(flatten)]
    pub depth_range: DepthRangeArgs,
    /// Reverse near and far colours.
    #[arg(long, default_value_t = false)]
    pub invert: bool,
}

/// Fixed near and far bounds for the depth map. Without them, the depth map
/// scales each frame to its own nearest and farthest depths.
#[derive(Debug, Clone, Copy, PartialEq, Args)]
pub struct DepthRangeArgs {
    #[arg(
        long,
        requires = "max_depth",
        help = "Fixed near depth bound in meters. Requires `--max-depth`"
    )]
    min_depth: Option<f32>,
    #[arg(
        long,
        requires = "min_depth",
        help = "Fixed far depth bound in meters. Requires `--min-depth`"
    )]
    max_depth: Option<f32>,
}

impl DepthRangeArgs {
    /// Whether either bound is given.
    const fn is_given(&self) -> bool {
        self.min_depth.is_some() || self.max_depth.is_some()
    }

    /// Returns the range between the two bounds, or `None` when neither is
    /// given.
    ///
    /// # Errors
    ///
    /// Returns [`DepthError::InvalidRange`] if the near bound is not positive
    /// or is not nearer than the far bound.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command, SetEffectCommand};
    /// use dp2_core::DepthRange;
    ///
    /// let cli = Cli::try_parse_from([
    ///     "dp2",
    ///     "set-effect",
    ///     "depth-map",
    ///     "--min-depth",
    ///     "1",
    ///     "--max-depth",
    ///     "4",
    /// ])?;
    /// let Command::SetEffect {
    ///     effect: SetEffectCommand::DepthMap(args),
    ///     ..
    /// } = cli.command
    /// else {
    ///     panic!("expected set-effect depth-map")
    /// };
    /// assert_eq!(args.depth_range.range()?, Some(DepthRange::new(1.0, 4.0)?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn range(&self) -> Result<Option<DepthRange>, DepthError> {
        // clap rejects one bound without the other, and only clap constructs
        // this type, so a missing bound means that both are missing.
        let (Some(min), Some(max)) = (self.min_depth, self.max_depth) else {
            return Ok(None);
        };
        DepthRange::new(min, max).map(Some)
    }
}

/// Arguments for `dp2 set-effect custom`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct CustomEffectArgs {
    /// Registered custom effect identifier.
    pub id: String,
    /// Key-value parameter pair (`KEY=VALUE`).
    #[arg(long = "param", value_parser = parse_key_val)]
    pub param: Vec<(String, String)>,
}

/// Why a `--param` value is not `KEY=VALUE`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParameterArgError {
    /// The value has no `=`.
    #[error("expected KEY=VALUE, got '{0}'")]
    MissingSeparator(String),
    /// The key before `=` is empty.
    #[error("the parameter key in '{0}' is empty")]
    EmptyKey(String),
}

fn parse_key_val(raw: &str) -> Result<(String, String), ParameterArgError> {
    let Some((key, value)) = raw.split_once('=') else {
        return Err(ParameterArgError::MissingSeparator(raw.into()));
    };
    if key.is_empty() {
        return Err(ParameterArgError::EmptyKey(raw.into()));
    }
    Ok((key.to_string(), value.to_string()))
}

/// How long the daemon keeps something that is not in use before it releases
/// it, from `--standby-after` and `--release-model-after`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleDelay {
    /// The daemon never releases it.
    Never,
    /// The daemon releases it after this long.
    After(Duration),
}

impl IdleDelay {
    /// The delay, or `None` for [`IdleDelay::Never`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2::IdleDelay;
    ///
    /// assert_eq!(
    ///     [
    ///         IdleDelay::After(Duration::from_secs(10)).delay(),
    ///         IdleDelay::Never.delay()
    ///     ],
    ///     [Some(Duration::from_secs(10)), None]
    /// );
    /// ```
    #[must_use]
    pub const fn delay(self) -> Option<Duration> {
        match self {
            Self::Never => None,
            Self::After(delay) => Some(delay),
        }
    }
}

/// Why an idle delay is neither a number of seconds nor `never`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("expected a number of seconds or 'never', got '{0}'")]
pub struct IdleDelayError(String);

/// Parses a number of seconds or `never`.
///
/// # Errors
///
/// Returns an [`IdleDelayError`] for any other value.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
///
/// use dp2::IdleDelay;
///
/// assert_eq!(
///     ["30".parse::<IdleDelay>()?, "never".parse()?],
///     [IdleDelay::After(Duration::from_secs(30)), IdleDelay::Never]
/// );
/// assert_eq!(
///     "soon".parse::<IdleDelay>().map_err(|err| err.to_string()),
///     Err("expected a number of seconds or 'never', got 'soon'".to_owned())
/// );
/// # Ok::<(), dp2::IdleDelayError>(())
/// ```
impl FromStr for IdleDelay {
    type Err = IdleDelayError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw == "never" {
            return Ok(Self::Never);
        }
        raw.parse()
            .map(|seconds| Self::After(Duration::from_secs(seconds)))
            .map_err(|_| IdleDelayError(raw.into()))
    }
}

/// A model file given with `--extra-model ID=PATH`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtraModel {
    /// The id under which the daemon lists the model.
    pub id: ModelId,
    /// The model file.
    pub path: PathBuf,
}

/// Why a `--extra-model` value is not `ID=PATH`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExtraModelError {
    /// The value has no `=`.
    #[error("expected ID=PATH, got '{0}'")]
    MissingSeparator(String),
    /// The id before `=` is empty.
    #[error("the model id in '{0}' is empty")]
    EmptyId(String),
    /// The path after `=` is empty.
    #[error("the model path in '{0}' is empty")]
    EmptyPath(String),
}

/// Parses `ID=PATH`.
///
/// # Errors
///
/// Returns an [`ExtraModelError`] if `raw` has no `=`, or if the id or the
/// path is empty.
///
/// # Examples
///
/// ```
/// use dp2::ExtraModel;
/// use dp2_core::ModelId;
///
/// assert_eq!(
///     "b=models/b.onnx".parse::<ExtraModel>()?,
///     ExtraModel {
///         id: ModelId::new("b"),
///         path: "models/b.onnx".into(),
///     }
/// );
/// # Ok::<(), dp2::ExtraModelError>(())
/// ```
impl FromStr for ExtraModel {
    type Err = ExtraModelError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let Some((id, path)) = raw.split_once('=') else {
            return Err(ExtraModelError::MissingSeparator(raw.into()));
        };
        if id.is_empty() {
            return Err(ExtraModelError::EmptyId(raw.into()));
        }
        if path.is_empty() {
            return Err(ExtraModelError::EmptyPath(raw.into()));
        }
        Ok(Self {
            id: ModelId::new(id),
            path: PathBuf::from(path),
        })
    }
}

/// Which source the daemon opens when it starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartupSource {
    /// None. The daemon waits for a source to be selected.
    Idle,
    /// The media session's default camera, if there is one.
    Default,
    /// The source with this name. The daemon fails to start if it cannot
    /// open it.
    Named(SourceName),
}

/// Resolves the Varlink socket path from an explicit option or
/// `xdg_runtime_dir`.
///
/// # Errors
///
/// Returns [`AppError::MissingSocketPath`] if neither `explicit` nor
/// `xdg_runtime_dir` is supplied.
///
/// # Examples
///
/// ```
/// use std::path::{Path, PathBuf};
///
/// use dp2::default_varlink_socket;
///
/// let sock = default_varlink_socket(None, Some(Path::new("/run/user/1000")))?;
/// assert_eq!(
///     sock,
///     PathBuf::from("/run/user/1000/uk.org.orangesquash.dp2")
/// );
/// # Ok::<(), dp2::AppError>(())
/// ```
pub fn default_varlink_socket(
    explicit: Option<&Path>,
    xdg_runtime_dir: Option<&Path>,
) -> Result<PathBuf, AppError> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }

    let Some(runtime_dir) = xdg_runtime_dir else {
        return Err(AppError::MissingSocketPath);
    };

    Ok(runtime_dir.join(INTERFACE_NAME))
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    fn run_args(flags: &[&str]) -> Result<RunArgs, clap::Error> {
        let cli = Cli::try_parse_from(["dp2", "run"].iter().chain(flags))?;
        let Command::Run(args) = cli.command else {
            panic!("expected run")
        };
        Ok(*args)
    }

    #[rstest]
    #[case::no_effect_option(&[], false)]
    #[case::effect(&["--effect", "passthrough"], true)]
    #[case::colormap(&["--colormap", "viridis"], true)]
    #[case::inverted(&["--invert-depth"], true)]
    #[case::depth_range(&["--min-depth", "1", "--max-depth", "4"], true)]
    fn an_effect_option_makes_the_command_line_choose_the_effect(
        #[case] flags: &[&str],
        #[case] chooses: bool,
    ) -> Result<(), clap::Error> {
        assert_eq!(run_args(flags)?.chooses_effect(), chooses);
        Ok(())
    }

    #[rstest]
    #[case::remembered(&[], Some("b"), Some("b"))]
    #[case::not_in_the_catalogue(&[], Some("gone"), Some("s"))]
    #[case::nothing_remembered(&[], None, Some("s"))]
    #[case::the_command_line_gives_a_model(&["--model", "m.onnx"], Some("b"), Some("m"))]
    fn the_remembered_model_is_primary_unless_the_command_line_gives_one(
        #[case] flags: &[&str],
        #[case] remembered: Option<&str>,
        #[case] expected: Option<&str>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("depthpro2-s.onnx"), b"")?;
        std::fs::write(dir.path().join("depthpro2-b.onnx"), b"")?;
        let directory = dir.path().to_string_lossy().into_owned();
        let mut all = vec!["--model-dir", directory.as_str(), "--no-auto-download"];
        all.extend_from_slice(flags);
        let args = run_args(&all)?;
        let remembered = remembered.map(ModelId::new);

        let (_, primary) =
            args.model_catalog_remembering(None::<&ModelCache<HfModelSource>>, remembered.as_ref());

        assert_eq!(primary, expected.map(ModelId::new));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[rstest]
    #[case::defaults(&[], ("11811160064", "16106127360"))]
    #[case::legacy(&["--child-memory-max", "8G"], ("8589934592", "8589934592"))]
    #[case::separate(
        &["--inference-memory-max", "2G", "--variant-worker-memory-max", "infinity"],
        ("2147483648", "infinity")
    )]
    #[case::specific_overrides_legacy(
        &["--variant-worker-memory-max", "16GiB", "--child-memory-max", "infinity"],
        ("infinity", "17179869184")
    )]
    fn selects_limits_for_both_kinds_of_child(
        #[case] flags: &[&str],
        #[case] expected: (&str, &str),
    ) -> Result<(), clap::Error> {
        let cli = Cli::try_parse_from(["dp2", "run"].into_iter().chain(flags.iter().copied()))?;
        let Command::Run(args) = cli.command else {
            panic!("expected run");
        };

        assert_eq!(
            (
                args.inference_memory_max().to_string(),
                args.variant_worker_memory_max().to_string()
            ),
            (expected.0.to_owned(), expected.1.to_owned())
        );
        Ok(())
    }

    #[rstest]
    #[case::on("on", DownloadsArg::On)]
    #[case::off("off", DownloadsArg::Off)]
    fn parses_set_downloads(
        #[case] value: &str,
        #[case] downloads: DownloadsArg,
    ) -> Result<(), clap::Error> {
        let cli = Cli::try_parse_from(["dp2", "set-downloads", value])?;

        assert_eq!(
            cli.command,
            Command::SetDownloads {
                socket: SocketArgs { socket: None },
                downloads,
            }
        );
        Ok(())
    }

    #[rstest]
    #[case::name("viridis", Colormap::Viridis)]
    #[case::british_alias("greyscale", Colormap::Grayscale)]
    fn parses_set_effect_colormaps(
        #[case] value: &str,
        #[case] colormap: Colormap,
    ) -> Result<(), clap::Error> {
        let cli = Cli::try_parse_from(["dp2", "set-effect", "depth-map", "--colormap", value])?;

        assert_matches!(
            cli.command,
            Command::SetEffect { effect: SetEffectCommand::DepthMap(args), .. }
                if args.colormap == colormap
        );
        Ok(())
    }

    #[rstest]
    #[case::only_min(&["--min-depth", "0.5"])]
    #[case::only_max(&["--max-depth", "8"])]
    fn rejects_half_a_depth_range(#[case] bounds: &[&str]) {
        let parsed = Cli::try_parse_from(
            ["dp2", "set-effect", "depth-map"]
                .into_iter()
                .chain(bounds.iter().copied()),
        );

        assert_matches!(parsed, Err(err) if err.kind() == clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn rejects_an_inverted_depth_range() -> Result<(), clap::Error> {
        let cli = Cli::try_parse_from([
            "dp2",
            "set-effect",
            "depth-map",
            "--min-depth",
            "5",
            "--max-depth",
            "1",
        ])?;
        let Command::SetEffect { effect, .. } = cli.command else {
            panic!("expected set-effect");
        };

        assert_matches!(
            effect.into_effect_config(),
            Err(DepthError::InvalidRange { min_meters, max_meters })
                if (min_meters, max_meters) == (5.0, 1.0)
        );
        Ok(())
    }

    #[rstest]
    #[case::no_separator("b", ExtraModelError::MissingSeparator("b".into()))]
    #[case::empty_id("=b.onnx", ExtraModelError::EmptyId("=b.onnx".into()))]
    #[case::empty_path("b=", ExtraModelError::EmptyPath("b=".into()))]
    fn rejects_malformed_extra_models(#[case] raw: &str, #[case] expected: ExtraModelError) {
        assert_eq!(raw.parse::<ExtraModel>(), Err(expected));
    }

    #[rstest]
    #[case::length_and_fov(&["--focal-length-px", "500", "--fov-degrees", "70"][..])]
    #[case::model_and_length(&["--focal-model", "f.onnx", "--focal-length-px", "500"][..])]
    fn rejects_more_than_one_focal_length_source(#[case] flags: &[&str]) {
        let parsed = Cli::try_parse_from(["dp2", "run"].into_iter().chain(flags.iter().copied()));

        assert_matches!(parsed, Err(err) if err.kind() == clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn offers_the_colormap_names() {
        let offered: Vec<String> = Colormap::value_variants()
            .iter()
            .filter_map(ValueEnum::to_possible_value)
            .map(|value| value.get_name().to_owned())
            .collect();
        let names: Vec<String> = Colormap::ALL
            .iter()
            .map(|colormap| colormap.name().to_owned())
            .collect();

        assert_eq!(offered, names);
    }

    #[test]
    fn parses_set_effect_custom_parameters() -> Result<(), clap::Error> {
        let cli = Cli::try_parse_from([
            "dp2",
            "set-effect",
            "--socket",
            "/tmp/dp2.sock",
            "custom",
            "depth-of-field",
            "--param",
            "aperture=2.8",
            "--param",
            "focus=1.5",
        ])?;

        let Command::SetEffect { socket, effect } = cli.command else {
            panic!("expected SetEffect command");
        };
        assert_eq!(socket.socket, Some(PathBuf::from("/tmp/dp2.sock")));
        assert_eq!(
            effect
                .into_effect_config()
                .expect("a custom effect has no depth range"),
            EffectConfig::Custom {
                id: EffectId::new("depth-of-field"),
                parameters: BTreeMap::from([
                    ("aperture".into(), "2.8".into()),
                    ("focus".into(), "1.5".into()),
                ]),
            }
        );
        Ok(())
    }

    #[rstest]
    #[case::downloads_enabled(&[][..])]
    #[case::downloads_disabled(&["--no-auto-download"][..])]
    fn catalogue_lists_every_known_model_and_prefers_a_cached_one(
        #[case] flags: &[&str],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("depthpro2-s.onnx"), b"cached")?;
        let cache_dir = dir.path().to_string_lossy().into_owned();
        let mut argv = vec!["dp2", "run", "--cache-dir", cache_dir.as_str()];
        argv.extend_from_slice(flags);
        let Command::Run(args) = Cli::try_parse_from(argv)?.command else {
            panic!("expected run");
        };

        let cache = args.model_cache(None)?;
        let (catalog, primary) = args.model_catalog_with_cache(cache.as_ref());

        let ids: Vec<String> = catalog
            .entries()
            .into_iter()
            .map(|entry| entry.metadata.id.to_string())
            .collect();
        assert_eq!(
            (ids, primary),
            (
                ["s", "s-stream4", "b", "b-stream4"]
                    .map(ToOwned::to_owned)
                    .to_vec(),
                Some(ModelId::new("s"))
            )
        );
        Ok(())
    }

    #[rstest]
    #[case::default(&[][..], Ok("https://huggingface.co/"))]
    #[case::override_(&["--hub-endpoint", "http://127.0.0.1:8088"][..], Ok("http://127.0.0.1:8088/"))]
    #[case::invalid(&["--hub-endpoint", "not a url"][..], Err(()))]
    fn parses_the_hub_endpoint(#[case] flags: &[&str], #[case] expected: Result<&str, ()>) {
        let mut argv = vec!["dp2", "run"];
        argv.extend_from_slice(flags);
        let parsed = Cli::try_parse_from(argv).map(|cli| match cli.command {
            Command::Run(args) => args.hub_endpoint.to_string(),
            other => panic!("expected run, got {other:?}"),
        });

        assert_eq!(parsed.as_deref().map_err(|_| ()), expected);
    }

    #[rstest]
    #[case::default(&[][..], GpuPolicy::Hardware)]
    #[case::any(&["--gpu", "any"][..], GpuPolicy::Any)]
    #[case::off(&["--gpu", "off"][..], GpuPolicy::Off)]
    fn parses_the_gpu_policy(
        #[case] flags: &[&str],
        #[case] expected: GpuPolicy,
    ) -> Result<(), clap::Error> {
        let mut argv = vec!["dp2", "run"];
        argv.extend_from_slice(flags);
        let Command::Run(args) = Cli::try_parse_from(argv)?.command else {
            panic!("expected run");
        };

        assert_eq!(GpuPolicy::from(args.gpu), expected);
        Ok(())
    }

    #[rstest]
    #[case::none(&[][..], &[][..])]
    #[case::repeated(
        &["--provider-library", "/opt/a.so", "--provider-library", "/opt/b.so"][..],
        &["/opt/a.so", "/opt/b.so"][..]
    )]
    fn passes_the_provider_libraries_to_the_depth_estimator(
        #[case] flags: &[&str],
        #[case] expected: &[&str],
    ) -> Result<(), clap::Error> {
        let mut argv = vec!["dp2", "run"];
        argv.extend_from_slice(flags);
        let Command::Run(args) = Cli::try_parse_from(argv)?.command else {
            panic!("expected run");
        };

        assert_eq!(
            args.depth_template().provider_libraries,
            expected.iter().map(PathBuf::from).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn default_varlink_socket_requires_explicit_or_runtime_dir() {
        assert_matches!(
            default_varlink_socket(None, None),
            Err(AppError::MissingSocketPath)
        );
    }
}
