// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use base64::{Engine, engine::general_purpose::STANDARD as BASE64_STANDARD};
use dp2_core::{
    CameraDiscoveryIssue, CameraState, CaptureFormat, Choice, Colormap, ComputeDevice, DepthError,
    DepthMapConfig, DepthMapEffect, DepthRange, Dimensions, DownloadPolicy, EffectConfig,
    EffectDescriptor, EffectError, EffectGroup, EffectId, ExecutionProvider, FrameRate, JobEnd,
    JobKind, JobResult, JobState, ModelDescriptor, ModelJob, ModelJobOutcome, ModelOutcome,
    ModelRefreshReport, ModelRefreshStatus, ModelState, ModelTier, ModelsSnapshot, ParameterKind,
    ParameterSpec, PassthroughEffect, PipelineStatus, PreviewFrame, PreviewStage, SourceKind,
    VideoDeviceDescriptor,
};
use serde::{Deserialize, Serialize};
use zlink::introspect;

/// Varlink wire representation of video frame dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct DimensionsInfo {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
}

impl From<Dimensions> for DimensionsInfo {
    fn from(value: Dimensions) -> Self {
        Self {
            width: value.width(),
            height: value.height(),
        }
    }
}

/// Varlink wire representation of an [`EffectDescriptor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct EffectInfo {
    /// Stable effect identifier.
    pub id: String,
    /// Human-readable effect name.
    pub name: String,
    /// Short summary of the effect's behaviour.
    pub description: String,
    /// Whether the effect requires Depth Pro 2 inference.
    pub requires_depth: bool,
    /// The group in which a user interface lists the effect, or null for an
    /// effect listed on its own.
    pub group: Option<EffectGroupInfo>,
    /// The parameters that the effect accepts.
    pub parameters: Vec<EffectParameterInfo>,
}

impl From<EffectDescriptor> for EffectInfo {
    fn from(value: EffectDescriptor) -> Self {
        Self {
            id: value.id.into(),
            name: value.name,
            description: value.description,
            requires_depth: value.requires_depth,
            group: value.group.map(EffectGroupInfo::from),
            parameters: value
                .parameters
                .into_iter()
                .map(EffectParameterInfo::from)
                .collect(),
        }
    }
}

/// Varlink wire representation of an [`EffectGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "EffectGroup", rename_all = "snake_case")]
pub enum EffectGroupInfo {
    /// Effects that change what is behind the subject.
    Background,
    /// Effects that restyle the whole scene.
    Scene,
    /// Effects that show the depth map itself.
    DepthView,
}

impl From<EffectGroup> for EffectGroupInfo {
    fn from(value: EffectGroup) -> Self {
        match value {
            EffectGroup::Background => Self::Background,
            EffectGroup::Scene => Self::Scene,
            EffectGroup::DepthView => Self::DepthView,
        }
    }
}

/// How a user interface offers the values of an effect parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "ParameterKind", rename_all = "snake_case")]
pub enum ParameterKindInfo {
    /// The user picks one of the parameter's `choices`.
    Choice,
    /// The user turns the parameter on or off, which sets it to `true` or
    /// `false`.
    Toggle,
}

/// Varlink wire representation of a [`Choice`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[zlink(rename = "ParameterChoice")]
pub struct ParameterChoiceInfo {
    /// The value that the effect receives.
    pub value: String,
    /// The label that a user interface shows.
    pub label: String,
}

impl From<Choice> for ParameterChoiceInfo {
    fn from(value: Choice) -> Self {
        Self {
            value: value.value,
            label: value.label,
        }
    }
}

/// Varlink wire representation of a [`ParameterSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[zlink(rename = "EffectParameter")]
pub struct EffectParameterInfo {
    /// The key under which the effect receives the value.
    pub key: String,
    /// The label that a user interface shows.
    pub label: String,
    /// The value that the effect uses when the parameter is not set.
    pub default: String,
    /// How a user interface offers the values.
    pub kind: ParameterKindInfo,
    /// The values to offer when `kind` is `choice`. The list is empty for a
    /// toggle.
    pub choices: Vec<ParameterChoiceInfo>,
}

impl From<ParameterSpec> for EffectParameterInfo {
    fn from(value: ParameterSpec) -> Self {
        let (kind, choices) = match value.kind {
            ParameterKind::Choice(choices) => (
                ParameterKindInfo::Choice,
                choices.into_iter().map(ParameterChoiceInfo::from).collect(),
            ),
            ParameterKind::Toggle => (ParameterKindInfo::Toggle, Vec::new()),
        };
        Self {
            key: value.key,
            label: value.label,
            default: value.default,
            kind,
            choices,
        }
    }
}

/// Varlink wire representation of an [`EffectConfig`]. The depth map takes
/// `depth_map`, other effects take `parameters`, and a request that sets the
/// field for a different effect is rejected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::CustomType)]
pub struct EffectSettings {
    /// Registered effect identifier (`"depth-map"`, `"passthrough"`, or a
    /// custom identifier).
    pub id: String,
    /// The depth map's settings. Omitting them for the depth map selects the
    /// default settings.
    pub depth_map: Option<DepthMapSettings>,
    /// Key-value parameters for every effect except the depth map and
    /// passthrough.
    pub parameters: Option<BTreeMap<String, String>>,
}

/// Varlink wire representation of a [`DepthMapConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, introspect::CustomType)]
pub struct DepthMapSettings {
    /// Colour palette applied to normalised inverse depth.
    pub colormap: ColormapInfo,
    /// The depths to map onto the ends of the palette, or null to scale each
    /// frame to its own nearest and farthest depths.
    pub range: Option<DepthRangeInfo>,
    /// Whether near and far colours are reversed.
    pub invert: bool,
}

/// Varlink wire representation of a [`DepthRange`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, introspect::CustomType)]
#[zlink(rename = "DepthRange")]
pub struct DepthRangeInfo {
    /// Near bound in metres.
    pub min_meters: f64,
    /// Far bound in metres. It must be greater than `min_meters`.
    pub max_meters: f64,
}

impl From<DepthRange> for DepthRangeInfo {
    fn from(value: DepthRange) -> Self {
        Self {
            min_meters: f64::from(value.min_meters()),
            max_meters: f64::from(value.max_meters()),
        }
    }
}

impl TryFrom<DepthRangeInfo> for DepthRange {
    type Error = DepthError;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Varlink floats are f64 while DepthRange bounds are f32 metres"
    )]
    fn try_from(value: DepthRangeInfo) -> Result<Self, Self::Error> {
        Self::new(value.min_meters as f32, value.max_meters as f32)
    }
}

impl From<&DepthMapConfig> for DepthMapSettings {
    fn from(value: &DepthMapConfig) -> Self {
        Self {
            colormap: value.colormap.into(),
            range: value.range.map(DepthRangeInfo::from),
            invert: value.invert,
        }
    }
}

impl TryFrom<DepthMapSettings> for DepthMapConfig {
    type Error = DepthError;

    fn try_from(value: DepthMapSettings) -> Result<Self, Self::Error> {
        Ok(Self {
            colormap: value.colormap.into(),
            range: value.range.map(DepthRange::try_from).transpose()?,
            invert: value.invert,
        })
    }
}

impl From<&EffectConfig> for EffectSettings {
    fn from(value: &EffectConfig) -> Self {
        match value {
            EffectConfig::DepthMap(cfg) => Self {
                id: DepthMapEffect::ID.to_string(),
                depth_map: Some(cfg.into()),
                parameters: None,
            },
            EffectConfig::Passthrough => Self {
                id: PassthroughEffect::ID.to_string(),
                depth_map: None,
                parameters: None,
            },
            EffectConfig::Custom { id, parameters } => Self {
                id: id.to_string(),
                depth_map: None,
                parameters: (!parameters.is_empty()).then(|| parameters.clone()),
            },
        }
    }
}

impl TryFrom<EffectSettings> for EffectConfig {
    type Error = EffectError;

    fn try_from(value: EffectSettings) -> Result<Self, Self::Error> {
        let mismatch = |field: &str| {
            Err(EffectError::UnexpectedField {
                effect: EffectId::new(value.id.as_str()),
                field: field.into(),
            })
        };
        match (
            value.id.as_str(),
            value.depth_map,
            value.parameters.as_ref(),
        ) {
            (DepthMapEffect::ID | PassthroughEffect::ID, _, Some(_)) => mismatch("parameters"),
            (DepthMapEffect::ID, depth_map, None) => Ok(Self::DepthMap(
                depth_map
                    .map(DepthMapConfig::try_from)
                    .transpose()?
                    .unwrap_or_default(),
            )),
            (_, Some(_), _) => mismatch("depth_map"),
            (PassthroughEffect::ID, None, None) => Ok(Self::Passthrough),
            (other, None, _) => Ok(Self::Custom {
                id: EffectId::new(other),
                parameters: value.parameters.clone().unwrap_or_default(),
            }),
        }
    }
}

/// Varlink wire representation of a selectable PipeWire video source or
/// imported looping video.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct SourceDeviceInfo {
    /// PipeWire `node.name` used to target this device.
    pub name: String,
    /// Human-readable description shown in menus.
    pub description: String,
    /// Whether this device was created from an imported looping video file.
    pub is_imported_video: bool,
    /// The imported file, when `is_imported_video` is true.
    pub video_path: Option<String>,
}

impl From<VideoDeviceDescriptor> for SourceDeviceInfo {
    fn from(value: VideoDeviceDescriptor) -> Self {
        Self {
            name: value.name.into(),
            description: value.description,
            is_imported_video: matches!(value.kind, SourceKind::ImportedVideo { .. }),
            video_path: match value.kind {
                SourceKind::Camera => None,
                SourceKind::ImportedVideo { path } => Some(path.display().to_string()),
            },
        }
    }
}

/// Varlink wire representation of a [`ModelTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "ModelTier", rename_all = "snake_case")]
pub enum ModelTierInfo {
    /// Depth Pro 2 S.
    Small,
    /// Depth Pro 2 B.
    Base,
    /// Depth Pro 2 L.
    Large,
    /// Depth Pro 2 H+.
    Huge,
    /// A model whose size is unknown.
    Custom,
}

impl From<ModelTier> for ModelTierInfo {
    fn from(value: ModelTier) -> Self {
        match value {
            ModelTier::Small => Self::Small,
            ModelTier::Base => Self::Base,
            ModelTier::Large => Self::Large,
            ModelTier::Huge => Self::Huge,
            ModelTier::Custom => Self::Custom,
        }
    }
}

/// Varlink wire representation of a Depth Pro 2 [`ModelDescriptor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct ModelInfo {
    /// Machine-readable model identifier.
    pub id: String,
    /// Human-readable model name.
    pub name: String,
    /// Short summary of speed and capabilities.
    pub description: String,
    /// Approximate parameter count, for example `24M`.
    pub size_label: String,
    /// Size tier of the model.
    pub tier: ModelTierInfo,
    /// Whether the model keeps temporal state between frames.
    pub streaming: bool,
    /// Whether the weights are on disk.
    pub state: ModelStateInfo,
    /// The unfinished job that selects this model, if there is one.
    pub job_id: Option<u64>,
    /// How the most recent job for this model ended, until the next job for
    /// it ends.
    pub last_job: Option<ModelJobOutcomeInfo>,
    /// Whether `RemoveModel` can remove the model now.
    pub removable: bool,
}

/// Varlink wire representation of an [`ExecutionProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "ExecutionProvider", rename_all = "snake_case")]
pub enum ExecutionProviderInfo {
    /// The CPU.
    Cpu,
    /// NVIDIA CUDA.
    Cuda,
    /// AMD `MIGraphX`.
    Migraphx,
    /// Intel `OpenVINO`.
    #[serde(rename = "openvino")]
    #[zlink(rename = "openvino")]
    OpenVino,
    /// The cross-vendor `WebGPU` provider.
    #[serde(rename = "webgpu")]
    #[zlink(rename = "webgpu")]
    WebGpu,
    /// Apple `CoreML`.
    #[serde(rename = "coreml")]
    #[zlink(rename = "coreml")]
    CoreMl,
}

impl From<ExecutionProvider> for ExecutionProviderInfo {
    fn from(value: ExecutionProvider) -> Self {
        match value {
            ExecutionProvider::Cpu => Self::Cpu,
            ExecutionProvider::Cuda => Self::Cuda,
            ExecutionProvider::Migraphx => Self::Migraphx,
            ExecutionProvider::OpenVino => Self::OpenVino,
            ExecutionProvider::WebGpu => Self::WebGpu,
            ExecutionProvider::CoreMl => Self::CoreMl,
        }
    }
}

/// Varlink wire representation of a [`ComputeDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "ComputeDevice", rename_all = "snake_case")]
pub enum ComputeDeviceInfo {
    /// The CPU.
    Cpu,
    /// A GPU.
    Gpu,
    /// The provider chooses the device and does not report it.
    Unknown,
}

impl From<ComputeDevice> for ComputeDeviceInfo {
    fn from(value: ComputeDevice) -> Self {
        match value {
            ComputeDevice::Cpu => Self::Cpu,
            ComputeDevice::Gpu => Self::Gpu,
            ComputeDevice::Unknown => Self::Unknown,
        }
    }
}

/// The execution provider that runs the active model, and the kind of device
/// that it runs the model on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct AcceleratorInfo {
    /// The execution provider.
    pub provider: ExecutionProviderInfo,
    /// The kind of device.
    pub device: ComputeDeviceInfo,
}

impl From<ExecutionProvider> for AcceleratorInfo {
    fn from(value: ExecutionProvider) -> Self {
        Self {
            provider: value.into(),
            device: value.device().into(),
        }
    }
}

/// Varlink wire representation of a [`CameraState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "CameraState", rename_all = "snake_case")]
pub enum CameraStateInfo {
    /// The camera was stopped: the input source is released and the virtual
    /// camera is closed.
    Stopped,
    /// No source delivers frames.
    WaitingForSource,
    /// Frames arrive, and the active effect waits for a depth model.
    WaitingForModel,
    /// Processed frames are being published.
    Streaming,
    /// The pipeline loop has ended, and the daemon is exiting.
    Exited,
}

impl From<CameraState> for CameraStateInfo {
    fn from(value: CameraState) -> Self {
        match value {
            CameraState::Stopped => Self::Stopped,
            CameraState::WaitingForSource => Self::WaitingForSource,
            CameraState::WaitingForModel => Self::WaitingForModel,
            CameraState::Streaming => Self::Streaming,
            CameraState::Exited => Self::Exited,
        }
    }
}

/// Varlink wire representation of a [`ModelJobOutcome`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[zlink(rename = "ModelJobOutcome")]
pub struct ModelJobOutcomeInfo {
    /// The job, so a client can match the outcome to a job that it started.
    pub job_id: u64,
    /// What the job did.
    pub kind: JobKindInfo,
    /// How the job ended for this model.
    pub result: JobResultInfo,
    /// What a refresh did with this model.
    pub refresh_status: Option<RefreshStatusInfo>,
    /// Explanation of a failure, a cancellation or a refresh warning.
    pub message: Option<String>,
}

impl From<ModelJobOutcome> for ModelJobOutcomeInfo {
    fn from(value: ModelJobOutcome) -> Self {
        let job_id = value.job_id.into();
        match value.outcome {
            ModelOutcome::Selection(end) => Self {
                job_id,
                kind: JobKindInfo::SelectModel,
                result: end.result().into(),
                refresh_status: None,
                message: end.message().map(ToOwned::to_owned),
            },
            ModelOutcome::Download(end) => Self {
                job_id,
                kind: JobKindInfo::DownloadModel,
                result: end.result().into(),
                refresh_status: None,
                message: end.message().map(ToOwned::to_owned),
            },
            ModelOutcome::Refresh { status, message } => Self {
                job_id,
                kind: JobKindInfo::RefreshModels,
                result: JobResultInfo::Done,
                refresh_status: Some(status.into()),
                message,
            },
        }
    }
}

/// Varlink wire representation of a [`ModelState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "ModelState", rename_all = "snake_case")]
pub enum ModelStateInfo {
    /// The weights are on disk, so selecting the model only loads it.
    Local,
    /// Selecting the model downloads the weights first.
    Remote,
}

impl From<ModelState> for ModelStateInfo {
    fn from(value: ModelState) -> Self {
        match value {
            ModelState::Local => Self::Local,
            ModelState::Remote => Self::Remote,
        }
    }
}

impl From<ModelDescriptor> for ModelInfo {
    fn from(value: ModelDescriptor) -> Self {
        Self {
            id: value.id.into(),
            name: value.name,
            description: value.description,
            size_label: value.size_label,
            tier: value.tier.into(),
            streaming: value.streaming,
            state: value.state.into(),
            job_id: value.job_id.map(u64::from),
            last_job: value.last_job.map(ModelJobOutcomeInfo::from),
            removable: value.removable,
        }
    }
}

/// Varlink wire representation of a downsampled RGBA8 preview frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct PreviewFrameInfo {
    /// Preview frame width in pixels.
    pub width: u32,
    /// Preview frame height in pixels.
    pub height: u32,
    /// Source frame sequence number.
    pub sequence: u64,
    /// Base64-encoded packed RGBA8 bytes (`width * height * 4` bytes decoded).
    pub rgba_base64: String,
}

impl From<PreviewFrame> for PreviewFrameInfo {
    fn from(value: PreviewFrame) -> Self {
        Self {
            width: value.dimensions.width(),
            height: value.dimensions.height(),
            sequence: value.sequence,
            rgba_base64: BASE64_STANDARD.encode(&value.rgba),
        }
    }
}

/// Varlink wire representation of a [`CameraDiscoveryIssue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "CameraDiscoveryIssue", rename_all = "snake_case")]
pub enum CameraDiscoveryIssueInfo {
    /// The user has no active local seat session and no cameras are visible.
    NoActiveSeat,
}

impl From<CameraDiscoveryIssue> for CameraDiscoveryIssueInfo {
    fn from(value: CameraDiscoveryIssue) -> Self {
        match value {
            CameraDiscoveryIssue::NoActiveSeat => Self::NoActiveSeat,
        }
    }
}

/// Varlink wire representation of a [`PipelineStatus`] snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::CustomType)]
pub struct StatusSnapshot {
    /// What the camera is doing.
    pub state: CameraStateInfo,
    /// A condition that can explain an empty camera list.
    pub camera_discovery_issue: Option<CameraDiscoveryIssueInfo>,
    /// Input PipeWire node name, once a source has been selected and opened.
    pub source_name: Option<String>,
    /// Input PipeWire node description, once a source has been selected and
    /// opened.
    pub source_description: Option<String>,
    /// Output virtual camera node name.
    pub sink_name: String,
    /// Output virtual camera node description.
    pub sink_description: String,
    /// Active effect settings.
    pub active_effect: EffectSettings,
    /// Active Depth Pro 2 model identifier, once a model is installed.
    pub active_model: Option<String>,
    /// What runs the active model, once a model is installed.
    pub accelerator: Option<AcceleratorInfo>,
    /// Total processed frames.
    pub frames_processed: u64,
    /// Total frames read and not published.
    pub frames_dropped: u64,
    /// Smoothed output frame rate in frames per second.
    pub current_fps: Option<f64>,
    /// Smoothed rate at which the depth estimator finishes depth maps, in
    /// maps per second. The estimator runs at its own rate, so it can be
    /// lower than the output frame rate.
    pub depth_fps: Option<f64>,
    /// The source's nominal frame rate in frames per second, while frames
    /// arrive and once the source knows it.
    pub input_fps: Option<f64>,
    /// The format in which the source receives its frames, while frames
    /// arrive and once the source knows it.
    pub input_format: Option<InputFormatInfo>,
    /// Most recent depth inference duration in milliseconds.
    pub last_inference_ms: Option<f64>,
    /// The age in milliseconds of the depth map for the most recent frame,
    /// from the submission of the map's frame to the submission of the most
    /// recent frame.
    pub depth_age_ms: Option<f64>,
    /// Most recent effect duration in milliseconds on the frame thread. For an
    /// effect on the GPU, this is the time to record and submit the GPU work,
    /// which finishes later.
    pub last_effect_ms: Option<f64>,
    /// Most recent focal length in pixels.
    pub last_focal_length_px: Option<f64>,
    /// Most recent frame dimensions.
    pub frame_dimensions: Option<DimensionsInfo>,
    /// Why the most recent frame was dropped, until a frame is published
    /// again.
    pub frame_error: Option<String>,
    /// Why the most recent source failed, until a source delivers a frame
    /// again.
    pub source_error: Option<String>,
    /// Whether effects move each depth map to the frame that they apply it
    /// to, where they can. `SetMotionCompensation` changes it.
    pub motion_compensation: bool,
}

impl From<&PipelineStatus> for StatusSnapshot {
    fn from(value: &PipelineStatus) -> Self {
        Self {
            state: value.state.into(),
            camera_discovery_issue: value.camera_discovery_issue.map(Into::into),
            source_name: value.source.as_ref().map(|source| source.name.to_string()),
            source_description: value
                .source
                .as_ref()
                .map(|source| source.description.clone()),
            sink_name: value.sink.name.clone(),
            sink_description: value.sink.description.clone(),
            active_effect: EffectSettings::from(&value.active_effect),
            active_model: value
                .active_model
                .as_ref()
                .map(|model| model.id.to_string()),
            accelerator: value
                .active_model
                .as_ref()
                .map(|model| model.execution_provider.into()),
            frames_processed: value.frames_processed,
            frames_dropped: value.frames_dropped,
            current_fps: value.current_fps,
            depth_fps: value.depth_fps,
            input_fps: value.input_frame_rate.map(FrameRate::per_second),
            input_format: value.input_format.map(InputFormatInfo::from),
            last_inference_ms: value.last_inference_ms,
            depth_age_ms: value.depth_age_ms,
            last_effect_ms: value.last_effect_ms,
            last_focal_length_px: value.last_focal_length_px.map(f64::from),
            frame_dimensions: value.frame_dimensions.map(DimensionsInfo::from),
            frame_error: value.frame_error.clone(),
            source_error: value.source_error.clone(),
            motion_compensation: value.motion_compensation,
        }
    }
}

/// Reply payload for `GetStatus` and `WatchStatus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::Type)]
pub struct StatusReply {
    /// Current pipeline status snapshot.
    pub status: StatusSnapshot,
}

/// Reply payload for `ListEffects`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct EffectsReply {
    /// Registered effects available for runtime switching.
    pub effects: Vec<EffectInfo>,
}

/// Reply payload for `GetEffect` and `SetEffect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, introspect::Type)]
pub struct EffectReply {
    /// Active effect settings.
    pub effect: EffectSettings,
}

/// Reply payload for `ListSources`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct SourcesReply {
    /// Discovered PipeWire video sources and imported looping videos.
    pub sources: Vec<SourceDeviceInfo>,
}

/// Reply payload for `SetSource` and `ImportVideo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct SourceReply {
    /// Selected or imported PipeWire node name.
    pub name: String,
    /// Human-readable description of the source.
    pub description: String,
}

/// Varlink wire representation of a [`CaptureFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "InputFormat", rename_all = "snake_case")]
pub enum InputFormatInfo {
    /// Red, green, blue and alpha bytes.
    Rgba,
    /// Red, green and blue bytes and an unused byte.
    Rgbx,
    /// Blue, green, red and alpha bytes.
    Bgra,
    /// Blue, green and red bytes and an unused byte.
    Bgrx,
    /// Red, green and blue bytes.
    Rgb,
    /// Blue, green and red bytes.
    Bgr,
    /// Packed YUV 4:2:2.
    Yuy2,
    /// Planar YUV 4:2:0.
    I420,
    /// Semi-planar YUV 4:2:0.
    Nv12,
    /// One JPEG image for each frame.
    Mjpeg,
}

impl From<CaptureFormat> for InputFormatInfo {
    fn from(value: CaptureFormat) -> Self {
        match value {
            CaptureFormat::Rgba => Self::Rgba,
            CaptureFormat::Rgbx => Self::Rgbx,
            CaptureFormat::Bgra => Self::Bgra,
            CaptureFormat::Bgrx => Self::Bgrx,
            CaptureFormat::Rgb => Self::Rgb,
            CaptureFormat::Bgr => Self::Bgr,
            CaptureFormat::Yuy2 => Self::Yuy2,
            CaptureFormat::I420 => Self::I420,
            CaptureFormat::Nv12 => Self::Nv12,
            CaptureFormat::Mjpeg => Self::Mjpeg,
        }
    }
}

/// Varlink wire representation of a [`DownloadPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "DownloadPolicy", rename_all = "snake_case")]
pub enum DownloadPolicyInfo {
    /// Models are downloaded when they are needed.
    Allowed,
    /// The user turned downloads off, and `SetDownloadsAllowed` can turn
    /// them on again.
    Off,
    /// Downloads are off and cannot be turned on.
    Locked,
}

impl From<DownloadPolicy> for DownloadPolicyInfo {
    fn from(value: DownloadPolicy) -> Self {
        match value {
            DownloadPolicy::Allowed => Self::Allowed,
            DownloadPolicy::Off => Self::Off,
            DownloadPolicy::Locked => Self::Locked,
        }
    }
}

/// Reply payload for `WatchModels`: the models, the unfinished jobs, and
/// whether downloads are allowed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct ModelsStateReply {
    /// Configured Depth Pro 2 model variants.
    pub models: Vec<ModelInfo>,
    /// Unfinished model jobs in creation order.
    pub jobs: Vec<ModelJobInfo>,
    /// Whether the daemon may download models.
    pub downloads: DownloadPolicyInfo,
}

impl From<ModelsSnapshot> for ModelsStateReply {
    fn from(value: ModelsSnapshot) -> Self {
        Self {
            models: value.models.into_iter().map(ModelInfo::from).collect(),
            jobs: value.jobs.into_iter().map(ModelJobInfo::from).collect(),
            downloads: value.downloads.into(),
        }
    }
}

/// Reply payload for `ListModels`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct ModelsReply {
    /// Configured Depth Pro 2 model variants.
    pub models: Vec<ModelInfo>,
    /// Whether the daemon may download models. While it may not, a
    /// `remote` model cannot be selected and `RefreshModels` fails.
    pub downloads: DownloadPolicyInfo,
}

/// Varlink wire representation of a [`ModelRefreshStatus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "RefreshStatus", rename_all = "snake_case")]
pub enum RefreshStatusInfo {
    /// A newer version was downloaded and installed.
    Updated,
    /// The cached file already matches the remote version.
    UpToDate,
    /// The refresh failed and the previously cached file remains in use.
    FallbackCached,
    /// The refresh failed and no usable cached file exists.
    Failed,
}

impl From<ModelRefreshStatus> for RefreshStatusInfo {
    fn from(value: ModelRefreshStatus) -> Self {
        match value {
            ModelRefreshStatus::Updated => Self::Updated,
            ModelRefreshStatus::UpToDate => Self::UpToDate,
            ModelRefreshStatus::FallbackCached => Self::FallbackCached,
            ModelRefreshStatus::Failed => Self::Failed,
        }
    }
}

/// Varlink wire representation of a [`ModelRefreshReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct ModelRefreshInfo {
    /// Model identifier that was checked.
    pub id: String,
    /// Outcome of the refresh.
    pub status: RefreshStatusInfo,
    /// Optional warning or error detail.
    pub message: Option<String>,
}

impl From<ModelRefreshReport> for ModelRefreshInfo {
    fn from(value: ModelRefreshReport) -> Self {
        Self {
            id: value.id.into(),
            status: value.status.into(),
            message: value.message,
        }
    }
}

/// Varlink wire representation of a [`JobKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "JobKind", rename_all = "snake_case")]
pub enum JobKindInfo {
    /// Download the model if necessary, load it, and make it active.
    SelectModel,
    /// Download the model, and make it active only if no model is active.
    DownloadModel,
    /// Refresh every cached model from its remote source.
    RefreshModels,
    /// Start the process that runs the installed model again after it failed.
    RestartModel,
    /// Make a variant of the installed model for its backend, and switch to
    /// it once it passes its check.
    MakeVariant,
}

impl From<JobKind> for JobKindInfo {
    fn from(value: JobKind) -> Self {
        match value {
            JobKind::SelectModel => Self::SelectModel,
            JobKind::DownloadModel => Self::DownloadModel,
            JobKind::RefreshModels => Self::RefreshModels,
            JobKind::RestartModel => Self::RestartModel,
            JobKind::MakeVariant => Self::MakeVariant,
        }
    }
}

/// Varlink wire representation of a [`JobState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "JobState", rename_all = "snake_case")]
pub enum JobStateInfo {
    /// Queued behind another job.
    Waiting,
    /// In progress.
    Running,
    /// Complete. The job's `result` says how it ended.
    Finished,
}

impl From<JobState> for JobStateInfo {
    fn from(value: JobState) -> Self {
        match value {
            JobState::Waiting => Self::Waiting,
            JobState::Running => Self::Running,
            JobState::Finished => Self::Finished,
        }
    }
}

/// Varlink wire representation of a [`JobResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "JobResult", rename_all = "snake_case")]
pub enum JobResultInfo {
    /// The job completed its work.
    Done,
    /// The job failed. The job's `message` explains why.
    Failed,
    /// The job was cancelled or replaced by a newer request.
    Canceled,
}

impl From<JobResult> for JobResultInfo {
    fn from(value: JobResult) -> Self {
        match value {
            JobResult::Done => Self::Done,
            JobResult::Failed => Self::Failed,
            JobResult::Canceled => Self::Canceled,
        }
    }
}

/// Varlink wire representation of a [`ModelJob`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[zlink(rename = "ModelJob")]
pub struct ModelJobInfo {
    /// Identifier for following or cancelling the job.
    pub id: u64,
    /// What the job does.
    pub kind: JobKindInfo,
    /// The model that a `select_model` job selects.
    pub model: Option<String>,
    /// Lifecycle state.
    pub state: JobStateInfo,
    /// How the job ended, once it is `finished`.
    pub result: Option<JobResultInfo>,
    /// Bytes received by the current download.
    pub received_bytes: Option<u64>,
    /// Total size of the current download.
    pub total_bytes: Option<u64>,
    /// Explanation of a failure or cancellation.
    pub message: Option<String>,
    /// Per-model outcomes of a finished `refresh_models` job.
    pub refresh_results: Vec<ModelRefreshInfo>,
}

impl From<ModelJob> for ModelJobInfo {
    fn from(value: ModelJob) -> Self {
        let progress = value.phase.progress();
        let end = value.phase.end();
        Self {
            id: value.id.into(),
            kind: value.target.kind().into(),
            model: value.target.model().map(|model| model.as_str().to_owned()),
            state: value.phase.state().into(),
            result: end.map(|end| end.result().into()),
            received_bytes: progress.map(|p| p.received_bytes),
            total_bytes: progress.and_then(|p| p.total_bytes),
            message: end.and_then(JobEnd::message).map(ToOwned::to_owned),
            refresh_results: value
                .refresh_results
                .into_iter()
                .map(ModelRefreshInfo::from)
                .collect(),
        }
    }
}

/// Reply payload for `SetModel` and `RefreshModels`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct JobReply {
    /// The queued job, or its latest state when following it.
    pub job: ModelJobInfo,
}

/// Reply payload for `ListJobs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct JobsReply {
    /// Unfinished model jobs.
    pub jobs: Vec<ModelJobInfo>,
}

/// Reply payload for `GetPreview` and `WatchPreview`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct PreviewReply {
    /// Downsampled RGBA8 preview frame, or `None` while the stage has no
    /// frame.
    pub frame: Option<PreviewFrameInfo>,
    /// PipeWire node for a client that requested a video stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<PreviewStreamInfo>,
}

/// The PipeWire node and dimensions of a preview stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
pub struct PreviewStreamInfo {
    /// PipeWire object serial.
    pub serial: u64,
    /// Dimensions of the stream's frames.
    pub size: DimensionsInfo,
}

/// Varlink wire representation of a [`PreviewStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "PreviewStage", rename_all = "snake_case")]
pub enum PreviewStageInfo {
    /// The frames that the source delivers.
    Input,
    /// The frames that the virtual camera publishes.
    Output,
}

impl From<PreviewStageInfo> for PreviewStage {
    fn from(value: PreviewStageInfo) -> Self {
        match value {
            PreviewStageInfo::Input => Self::Input,
            PreviewStageInfo::Output => Self::Output,
        }
    }
}

impl From<PreviewStage> for PreviewStageInfo {
    fn from(value: PreviewStage) -> Self {
        match value {
            PreviewStage::Input => Self::Input,
            PreviewStage::Output => Self::Output,
        }
    }
}

/// Reply payload for state-mutating control operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::Type)]
pub struct AckReply {
    /// Always `true` when the request was accepted.
    pub ok: bool,
}

/// Varlink wire representation of a [`Colormap`]. Its names are
/// [`Colormap::name`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, introspect::CustomType)]
#[serde(rename_all = "snake_case")]
#[zlink(rename = "Colormap", rename_all = "snake_case")]
pub enum ColormapInfo {
    /// The Turbo palette.
    Turbo,
    /// The Viridis palette.
    Viridis,
    /// The Magma palette.
    Magma,
    /// Linear greyscale.
    Grayscale,
}

impl From<Colormap> for ColormapInfo {
    fn from(value: Colormap) -> Self {
        match value {
            Colormap::Turbo => Self::Turbo,
            Colormap::Viridis => Self::Viridis,
            Colormap::Magma => Self::Magma,
            Colormap::Grayscale => Self::Grayscale,
        }
    }
}

impl From<ColormapInfo> for Colormap {
    fn from(value: ColormapInfo) -> Self {
        match value {
            ColormapInfo::Turbo => Self::Turbo,
            ColormapInfo::Viridis => Self::Viridis,
            ColormapInfo::Magma => Self::Magma,
            ColormapInfo::Grayscale => Self::Grayscale,
        }
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use dp2_core::{
        ActiveModel, EffectRegistry, JobPhase, JobTarget, PipelineController, SinkInfo,
    };
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[test]
    fn effect_info_flattens_choice_and_toggle_parameters() {
        let choice = |value: &str, label: &str| ParameterChoiceInfo {
            value: value.into(),
            label: label.into(),
        };

        assert_eq!(
            EffectInfo::from(DepthMapEffect::static_descriptor()),
            EffectInfo {
                id: "depth-map".into(),
                name: "Depth Map".into(),
                description:
                    "Renders the Depth Pro 2 metric depth map with a configurable colormap".into(),
                requires_depth: true,
                group: Some(EffectGroupInfo::DepthView),
                parameters: vec![
                    EffectParameterInfo {
                        key: "colormap".into(),
                        label: "Color Map".into(),
                        default: "turbo".into(),
                        kind: ParameterKindInfo::Choice,
                        choices: vec![
                            choice("turbo", "Turbo"),
                            choice("viridis", "Viridis"),
                            choice("magma", "Magma"),
                            choice("grayscale", "Grayscale"),
                        ],
                    },
                    EffectParameterInfo {
                        key: "invert".into(),
                        label: "Inverted Depth".into(),
                        default: "false".into(),
                        kind: ParameterKindInfo::Toggle,
                        choices: Vec::new(),
                    },
                ],
            }
        );
    }

    #[rstest]
    #[case::selection_failed(
        ModelOutcome::Selection(JobEnd::Failed { message: "offline".into() }),
        JobKindInfo::SelectModel,
        JobResultInfo::Failed,
        None,
        Some("offline"),
    )]
    #[case::selection_done(
        ModelOutcome::Selection(JobEnd::Done),
        JobKindInfo::SelectModel,
        JobResultInfo::Done,
        None,
        None
    )]
    #[case::refresh(
        ModelOutcome::Refresh {
            status: ModelRefreshStatus::FallbackCached,
            message: Some("no space".into()),
        },
        JobKindInfo::RefreshModels,
        JobResultInfo::Done,
        Some(RefreshStatusInfo::FallbackCached),
        Some("no space"),
    )]
    fn model_job_outcomes_flatten_onto_the_wire(
        #[case] outcome: ModelOutcome,
        #[case] kind: JobKindInfo,
        #[case] result: JobResultInfo,
        #[case] refresh_status: Option<RefreshStatusInfo>,
        #[case] message: Option<&str>,
    ) {
        let wire = ModelJobOutcomeInfo::from(ModelJobOutcome {
            job_id: 7.into(),
            outcome,
        });

        assert_eq!(
            wire,
            ModelJobOutcomeInfo {
                job_id: 7,
                kind,
                result,
                refresh_status,
                message: message.map(ToOwned::to_owned),
            }
        );
    }

    #[rstest]
    #[case::waiting(JobPhase::Waiting, JobStateInfo::Waiting, None, None, None)]
    #[case::downloading(
        JobPhase::Running {
            progress: Some(dp2_core::JobProgress { received_bytes: 5, total_bytes: Some(10) }),
        },
        JobStateInfo::Running,
        None,
        Some((5, Some(10))),
        None,
    )]
    #[case::canceled(
        JobPhase::Finished(JobEnd::Canceled { reason: "replaced".into() }),
        JobStateInfo::Finished,
        Some(JobResultInfo::Canceled),
        None,
        Some("replaced"),
    )]
    fn model_jobs_flatten_onto_the_wire(
        #[case] phase: JobPhase,
        #[case] state: JobStateInfo,
        #[case] result: Option<JobResultInfo>,
        #[case] progress: Option<(u64, Option<u64>)>,
        #[case] message: Option<&str>,
    ) {
        let wire = ModelJobInfo::from(ModelJob {
            id: 3.into(),
            target: JobTarget::SelectModel(dp2_core::ModelId::new("s")),
            phase,
            refresh_results: Vec::new(),
        });

        assert_eq!(
            wire,
            ModelJobInfo {
                id: 3,
                kind: JobKindInfo::SelectModel,
                model: Some("s".into()),
                state,
                result,
                received_bytes: progress.map(|(received, _)| received),
                total_bytes: progress.and_then(|(_, total)| total),
                message: message.map(ToOwned::to_owned),
                refresh_results: Vec::new(),
            }
        );
    }

    #[test]
    fn effect_settings_round_trip_every_colormap_by_its_name()
    -> Result<(), Box<dyn std::error::Error>> {
        let seen = Colormap::ALL
            .into_iter()
            .map(|colormap| {
                let cfg = EffectConfig::DepthMap(DepthMapConfig {
                    colormap,
                    range: Some(DepthRange::new(0.5, 8.0)?),
                    invert: true,
                });
                let wire = EffectSettings::from(&cfg);
                let name = serde_json::to_value(&wire)?["depth_map"]["colormap"].clone();
                Ok((name, EffectConfig::try_from(wire)?))
            })
            .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;

        let expected: Vec<(serde_json::Value, EffectConfig)> = Colormap::ALL
            .into_iter()
            .map(|colormap| {
                (
                    serde_json::Value::from(colormap.name()),
                    EffectConfig::DepthMap(DepthMapConfig {
                        colormap,
                        range: DepthRange::new(0.5, 8.0).ok(),
                        invert: true,
                    }),
                )
            })
            .collect();
        assert_eq!(seen, expected);
        Ok(())
    }

    #[test]
    fn custom_passthrough_round_trips_without_parameters() -> Result<(), EffectError> {
        let config = EffectConfig::Custom {
            id: EffectId::new("passthrough"),
            parameters: BTreeMap::new(),
        };

        assert_eq!(
            EffectConfig::try_from(EffectSettings::from(&config))?,
            EffectConfig::Passthrough
        );
        Ok(())
    }

    #[test]
    fn effect_settings_reject_an_inverted_depth_range() {
        let wire = EffectSettings {
            id: "depth-map".into(),
            depth_map: Some(DepthMapSettings {
                colormap: ColormapInfo::Turbo,
                range: Some(DepthRangeInfo {
                    min_meters: 5.0,
                    max_meters: 1.0,
                }),
                invert: false,
            }),
            parameters: None,
        };

        assert_matches!(EffectConfig::try_from(wire), Err(EffectError::Depth(_)));
    }

    #[rstest]
    #[case::depth_map_with_parameters("depth-map", false, true, "parameters")]
    #[case::passthrough_with_parameters("passthrough", false, true, "parameters")]
    #[case::passthrough_with_depth_map("passthrough", true, false, "depth_map")]
    #[case::custom_with_depth_map("depth-fog", true, false, "depth_map")]
    fn effect_settings_reject_fields_for_another_effect(
        #[case] id: &str,
        #[case] with_depth_map: bool,
        #[case] with_parameters: bool,
        #[case] field: &str,
    ) {
        let wire = EffectSettings {
            id: id.into(),
            depth_map: with_depth_map.then(|| DepthMapSettings::from(&DepthMapConfig::default())),
            parameters: with_parameters.then(BTreeMap::new),
        };

        assert_eq!(
            EffectConfig::try_from(wire),
            Err(EffectError::UnexpectedField {
                effect: EffectId::new(id),
                field: field.into(),
            })
        );
    }

    #[test]
    fn effect_settings_without_depth_map_settings_select_the_default_depth_map()
    -> Result<(), EffectError> {
        let wire = EffectSettings {
            id: "depth-map".into(),
            depth_map: None,
            parameters: None,
        };

        assert_eq!(
            EffectConfig::try_from(wire)?,
            EffectConfig::DepthMap(DepthMapConfig::default())
        );
        Ok(())
    }

    #[test]
    fn effect_settings_reject_an_unknown_colormap() {
        let parsed = serde_json::from_str::<EffectSettings>(
            r#"{"id": "depth-map", "depth_map": {"colormap": "neon", "invert": false}}"#,
        );

        assert_matches!(parsed, Err(err) if err.to_string().contains("neon"));
    }

    #[test]
    fn execution_providers_use_their_lowercase_names_on_the_wire() -> serde_json::Result<()> {
        let providers = [
            ExecutionProviderInfo::Cpu,
            ExecutionProviderInfo::Cuda,
            ExecutionProviderInfo::Migraphx,
            ExecutionProviderInfo::OpenVino,
            ExecutionProviderInfo::WebGpu,
            ExecutionProviderInfo::CoreMl,
        ];

        assert_eq!(
            serde_json::to_string(&providers)?,
            r#"["cpu","cuda","migraphx","openvino","webgpu","coreml"]"#
        );
        Ok(())
    }

    #[test]
    fn the_status_reports_the_active_model_and_the_input_rate()
    -> Result<(), Box<dyn std::error::Error>> {
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "dp2-depth".into(),
                description: "Depth".into(),
            },
        )
        .build()?;
        let status = PipelineStatus {
            active_model: Some(ActiveModel {
                id: dp2_core::ModelId::new("b"),
                execution_provider: ExecutionProvider::Migraphx,
            }),
            input_frame_rate: FrameRate::new(25, 1),
            input_format: Some(CaptureFormat::Mjpeg),
            ..controller.status()
        };

        let snapshot = StatusSnapshot::from(&status);

        assert_eq!(
            (
                snapshot.active_model,
                snapshot.accelerator,
                snapshot.input_fps,
                snapshot.input_format
            ),
            (
                Some("b".to_owned()),
                Some(AcceleratorInfo {
                    provider: ExecutionProviderInfo::Migraphx,
                    device: ComputeDeviceInfo::Gpu,
                }),
                Some(25.0),
                Some(InputFormatInfo::Mjpeg)
            )
        );
        Ok(())
    }
}
