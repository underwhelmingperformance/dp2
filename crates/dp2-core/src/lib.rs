// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Domain types, dependency-injection traits, frame effects, and pipeline
//! orchestration for `dp2`.

mod accelerator;
mod async_depth;
mod capture;
mod changes;
mod depth;
mod depth_resize;
mod dynamic;
mod effect;
mod effects;
mod error;
mod frame;
mod hardware_jpeg;
mod idle;
mod jobs;
mod motion;
mod output_memory;
mod parameters;
mod pci;
mod pipeline;
mod ports;
mod preview;
mod source_state;
mod source_stop;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use accelerator::{ActiveModel, ComputeDevice, ExecutionProvider};
pub use async_depth::{
    AsyncDepthEstimator, CompletedDepth, EstimatorRelease, Submission, ThreadedDepth,
};
pub use capture::{
    CaptureFormat, CapturedFrame, CapturedPixels, CpuImporter, DmaBufPlane, FrameImport,
    FrameImporter, ImportError, YuvMatrix, YuvRange,
};
pub use changes::{ChangeNotifier, ChangeSubscription};
pub use depth::{DepthMap, DepthRange};
pub use depth_resize::{resize_depth_bilinear, sample_axis};
pub use dynamic::{DeferredVideoSink, DynamicDepthEstimator, DynamicVideoSource};
pub use effect::{
    BuiltInEffect, Colormap, DepthMapConfig, DepthMapEffect, EffectConfig, EffectDecorator,
    EffectDescriptor, EffectFactory, EffectId, EffectRegistry, FrameEffect, PassthroughEffect,
};
pub use effects::{
    Anaglyph3dConfig, Anaglyph3dEffect, Anaglyph3dEffectFactory, AnaglyphStrength, BackdropStyle,
    BackgroundBlurConfig, BackgroundBlurEffect, BackgroundBlurEffectFactory,
    BackgroundReplaceConfig, BackgroundReplaceEffect, BackgroundReplaceEffectFactory,
    ColourPopConfig, ColourPopEffect, ColourPopEffectFactory, ColourPopStyle, ContourSpacing,
    ContourStyle, DepthContoursConfig, DepthContoursEffect, DepthContoursEffectFactory,
    DepthFogConfig, DepthFogEffect, DepthFogEffectFactory, DepthOfFieldConfig, DepthOfFieldEffect,
    DepthOfFieldEffectFactory, DepthRelightConfig, DepthRelightEffect, DepthRelightEffectFactory,
    FogDensity, FogTint, RelightPreset, SplitViewConfig, SplitViewEffect, SplitViewEffectFactory,
    auto_subject_depth_meters, box_blur_rgb8, parse_hex_rgb,
};
pub use error::{
    DepthError, EffectError, ErrorCause, FrameError, InvalidValue, ModelControlError,
    PipelineError, SinkError, SourceError,
};
pub use frame::{DeviceFrame, Dimensions, FrameRate, PixelFormat, VideoFrame};
pub use hardware_jpeg::{DecodedJpeg, HardwareDecodeError, HardwareJpegDecoder, PendingJpeg};
pub use idle::{IdleDelay, IdleDelayError};
pub use jobs::{
    DownloadPolicy, JobBoard, JobEnd, JobHandle, JobId, JobKind, JobPhase, JobProgress, JobResult,
    JobState, JobSubscription, JobTarget, ModelJob, ModelsSnapshot,
};
pub use motion::{
    DepthFollower, LumaPyramid, MotionCompensation, MotionField, MotionVector, PyramidLayout,
};
pub use output_memory::{OutputKind, OutputMemory, OutputMemoryAllocator, PendingWrite};
pub use parameters::{Choice, EffectGroup, ParameterKind, ParameterSpec};
pub use pci::{InvalidPciAddress, PciAddress};
pub use pipeline::{
    CameraDiscoveryIssue, CameraState, EndOfStream, Pipeline, PipelineBuilder, PipelineController,
    PipelineStatus, StateObserver, StepOutcome,
};
pub use ports::{
    Clock, DepthEstimator, EstimatorSink, InputFrames, InvalidSourceName, ModelControl,
    ModelDescriptor, ModelId, ModelJobOutcome, ModelOutcome, ModelRefreshReport,
    ModelRefreshStatus, ModelState, ModelTier, OutputDevice, SettingsStore, SinkInfo,
    SourceFactory, SourceInfo, SourceKind, SourceName, SourceTarget, SystemClock, UserSettings,
    VideoDeviceDescriptor, VideoSink, VideoSource,
};
pub use preview::{
    CameraDemand, InputPreviewDemand, InvalidPreviewWidth, OutputPreviewDemand, OutputPreviewWatch,
    PreviewFrame, PreviewOutput, PreviewOutputFactory, PreviewStage, PreviewWidth,
    downsample_preview,
};
pub use source_stop::{SourceStop, StopRegistration};
