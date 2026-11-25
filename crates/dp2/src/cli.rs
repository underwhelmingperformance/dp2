// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use dp2_core::{
    Colormap, DepthError, DepthMapConfig, DepthRange, Dimensions, EffectConfig, EffectId, ModelId,
    PixelFormat,
};
use dp2_depth::{
    DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy, HUGGING_FACE_ENDPOINT,
    HfModelSource, ModelCache, ModelCatalog, OsStagingStorage, RemoteError, Url,
    builtin_model_specs,
};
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
        name: Option<String>,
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
        name: String,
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
        id: String,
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
        id: u64,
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
    /// Remove a downloaded model from the model cache of a running daemon.
    RemoveModel {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Model identifier from `dp2 list-models`.
        id: String,
    },
    /// Cancel an unfinished model job.
    CancelJob {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Job identifier from `dp2 list-jobs`.
        id: u64,
    },
    /// Download or refresh a Depth Pro 2 model directly into the local cache.
    DownloadModel {
        /// Model identifier (`s`, `s-stream4`, `b`, or `b-stream4`).
        id: String,
        /// Override local model cache directory.
        #[arg(long, env = "DP2_CACHE_DIR")]
        cache_dir: Option<PathBuf>,
        /// Base URL of the Hugging Face Hub or a compatible mirror.
        #[arg(long, env = "DP2_HUB_ENDPOINT", default_value = HUGGING_FACE_ENDPOINT)]
        hub_endpoint: Url,
    },
    /// Fetch a downsampled RGBA8 preview frame (JSON with base64 payload).
    Preview {
        /// Shared Varlink socket option.
        #[command(flatten)]
        socket: SocketArgs,
        /// Maximum preview width in pixels.
        #[arg(long, default_value_t = 240)]
        max_width: u32,
    },
    /// Reset Depth Pro 2 temporal streaming state over Varlink.
    ResetDepth(SocketArgs),
    /// Stop the camera: release the input source and close the virtual
    /// camera, keeping the daemon running.
    Stop(SocketArgs),
    /// Start a stopped camera, opening the selected source again.
    Start(SocketArgs),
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
pub struct RunArgs {
    /// Target PipeWire video node name, serial, or object ID.
    #[arg(long)]
    pub source: Option<String>,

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
    #[arg(long, default_value_t = 30)]
    pub framerate: u32,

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

    /// Disable downloading and refreshing Depth Pro 2 models, and stop clients
    /// from turning downloads on. Models already in the cache directory remain
    /// selectable and can be removed.
    #[arg(long, default_value_t = false)]
    pub no_auto_download: bool,

    /// Base URL of the Hugging Face Hub or a compatible mirror, used for
    /// model downloads.
    #[arg(long, env = "DP2_HUB_ENDPOINT", default_value = HUGGING_FACE_ENDPOINT)]
    pub hub_endpoint: Url,

    /// Additional selectable model entries in `ID=PATH` format.
    #[arg(long = "extra-model", value_parser = parse_model_spec)]
    pub extra_models: Vec<(String, PathBuf)>,

    /// Optional path to the Depth Pro 2 focal-length estimator ONNX model.
    #[arg(long, env = "DP2_FOCAL_MODEL_PATH")]
    pub focal_model: Option<PathBuf>,

    /// Known horizontal focal length in pixels for the input camera.
    #[arg(long)]
    pub focal_length_px: Option<f32>,

    /// Assumed horizontal field of view in degrees when neither focal length
    /// nor focal model is set.
    #[arg(long, default_value_t = 60.0)]
    pub fov_degrees: f32,

    /// Path to the ONNX Runtime shared library (`libonnxruntime.so`).
    #[arg(long, env = "ORT_DYLIB_PATH")]
    pub ort_dylib: Option<PathBuf>,

    /// Optional ONNX Runtime intra-op thread count.
    #[arg(long)]
    pub ort_threads: Option<usize>,

    /// Hardware execution provider preference (`auto`, `cuda`, `rocm`,
    /// `migraphx`, `openvino`, `webgpu`, `coreml`, or `cpu`).
    #[arg(long, env = "DP2_EXECUTION_PROVIDER", default_value_t = ExecutionProviderPreference::Auto)]
    pub execution_provider: ExecutionProviderPreference,

    /// Path where the Varlink control Unix socket will be bound when not
    /// inherited from systemd socket activation (`LISTEN_FDS`).
    #[arg(long, env = "DP2_VARLINK_SOCKET")]
    pub varlink_socket: Option<PathBuf>,

    /// Initial frame effect active at start-up.
    #[arg(long, value_enum, default_value_t = EffectPresetArg::DepthMap)]
    pub effect: EffectPresetArg,

    /// Initial colour palette when `--effect depth-map` is selected.
    #[arg(long, value_enum, default_value_t = Colormap::Turbo)]
    pub colormap: Colormap,

    /// Fixed depth bounds for the depth map.
    #[command(flatten)]
    pub depth_range: DepthRangeArgs,

    /// Reverse near and far depth colours.
    #[arg(long, default_value_t = false)]
    pub invert_depth: bool,
}

impl RunArgs {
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
    /// assert_eq!(args.source_config().target, SourceTarget::named("cam0"));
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
        cfg.framerate_num = self.framerate.max(1);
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

    /// Builds the primary [`DepthPro2Config`] when `--model` was supplied.
    ///
    /// # Examples
    ///
    /// ```
    /// use clap::Parser;
    /// use dp2::{Cli, Command};
    /// use dp2_depth::FocalLengthPolicy;
    ///
    /// let cli = Cli::try_parse_from([
    ///     "dp2",
    ///     "run",
    ///     "--model",
    ///     "m.onnx",
    ///     "--focal-length-px",
    ///     "525.0",
    /// ])?;
    /// let Command::Run(args) = cli.command else {
    ///     panic!("expected run")
    /// };
    /// let cfg = args.depth_config().expect("model provided");
    /// assert_eq!(cfg.focal_length, FocalLengthPolicy::FixedPx(525.0));
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn depth_config(&self) -> Option<DepthPro2Config> {
        self.model.as_ref().map(|model_path| DepthPro2Config {
            model_path: model_path.clone(),
            ort_dylib_path: self.ort_dylib.clone(),
            focal_length: self.focal_policy(),
            intra_threads: self.ort_threads,
            execution_provider: self.execution_provider,
        })
    }

    /// Builds the [`ModelCatalog`] combining `--model-dir`, `--model`, and
    /// `--extra-model` entries, returning both the catalogue and the initial
    /// model identifier: the `--model` entry, or else the first model whose
    /// file is on disk.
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
    /// assert_eq!(catalog.models().len(), 2);
    /// # Ok::<(), clap::Error>(())
    /// ```
    #[must_use]
    pub fn model_catalog(&self) -> (ModelCatalog, Option<ModelId>) {
        let focal = self.focal_policy();
        let mut catalog = self
            .model_dir
            .as_deref()
            .map_or_else(ModelCatalog::new, |dir| {
                ModelCatalog::from_directory(
                    dir,
                    self.ort_dylib.as_deref(),
                    &focal,
                    self.ort_threads,
                )
            })
            .with_execution_provider(self.execution_provider);

        let mut primary_id = None;
        if let Some(cfg) = self.depth_config() {
            let entry = ModelCatalog::entry_from_config(None, cfg);
            primary_id = Some(entry.descriptor.id.clone());
            catalog.register(entry);
        }

        for (id, path) in &self.extra_models {
            let cfg = DepthPro2Config {
                model_path: path.clone(),
                ..self.depth_template()
            };
            catalog.register(ModelCatalog::entry_from_config(
                Some(ModelId::new(id.clone())),
                cfg,
            ));
        }

        if primary_id.is_none() {
            primary_id = catalog.first_local_id();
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

    /// Builds the catalogue from [`RunArgs::model_catalog`] and the models of
    /// `cache`. Models already in the cache are always listed. Models that
    /// would need a download are listed only when `--no-auto-download` is
    /// absent.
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
    /// assert_eq!((catalog.models().len(), primary), (4, None));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn model_catalog_with_cache<S>(
        &self,
        cache: Option<&ModelCache<S>>,
    ) -> (ModelCatalog, Option<ModelId>) {
        let (mut catalog, mut primary_id) = self.model_catalog();
        if let Some(cache) = cache {
            catalog = catalog.with_cached_models(cache, &self.depth_template());
            if primary_id.is_none() {
                primary_id = catalog.first_local_id();
            }
        }
        (catalog, primary_id)
    }

    fn depth_template(&self) -> DepthPro2Config {
        DepthPro2Config {
            model_path: PathBuf::new(),
            ort_dylib_path: self.ort_dylib.clone(),
            focal_length: self.focal_policy(),
            intra_threads: self.ort_threads,
            execution_provider: self.execution_provider,
        }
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
        Ok(match self.effect {
            EffectPresetArg::DepthMap => EffectConfig::DepthMap(DepthMapConfig {
                colormap: self.colormap,
                range: self.depth_range.range()?,
                invert: self.invert_depth,
            }),
            EffectPresetArg::Passthrough => EffectConfig::Passthrough,
        })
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
    /// Fixed near depth bound in metres. Requires `--max-depth`.
    #[arg(long, requires = "max_depth")]
    min_depth: Option<f32>,
    /// Fixed far depth bound in metres. Requires `--min-depth`.
    #[arg(long, requires = "min_depth")]
    max_depth: Option<f32>,
}

impl DepthRangeArgs {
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

fn parse_key_val(raw: &str) -> Result<(String, String), String> {
    let Some((key, value)) = raw.split_once('=') else {
        return Err(format!("expected KEY=VALUE parameter, got '{raw}'"));
    };
    if key.is_empty() {
        return Err("parameter key must not be empty".into());
    }
    Ok((key.to_string(), value.to_string()))
}

fn parse_model_spec(raw: &str) -> Result<(String, PathBuf), String> {
    let Some((id, path)) = raw.split_once('=') else {
        return Err(format!("expected ID=PATH model specification, got '{raw}'"));
    };
    if id.is_empty() || path.is_empty() {
        return Err(format!("invalid model specification '{raw}'"));
    }
    Ok((id.to_string(), PathBuf::from(path)))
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

        let ids: Vec<String> = catalog.models().into_iter().map(|m| m.id.into()).collect();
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

    #[test]
    fn default_varlink_socket_requires_explicit_or_runtime_dir() {
        assert_matches!(
            default_varlink_socket(None, None),
            Err(AppError::MissingSocketPath)
        );
    }
}
