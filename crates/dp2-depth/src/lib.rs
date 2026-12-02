// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Depth Pro 2 ONNX Runtime inference adapter implementing
//! [`dp2_core::DepthEstimator`], with a model cache and a manager that runs
//! model downloads and loads as background jobs.

mod catalog;
mod config;
mod device_tensor;
#[cfg(test)]
mod fakes;
mod manager;
mod onnx;
mod onnx_error;
mod pixel_input;
mod preprocess;
mod provider_library;
mod remote;
mod revision;
mod shared_tensor;
mod store;
mod stream_state;
mod variant;

pub use catalog::{ModelCatalog, ModelEntry, ModelMetadata, ModelOrigin};
pub use config::{
    DEFAULT_FOV_DEGREES, DepthPro2Config, ExecutionProviderPreference, FocalLengthPolicy,
    StateMemory, UnknownExecutionProvider, default_ort_dylib_name,
};
pub use device_tensor::DeviceTensor;
pub use manager::{
    EstimatorLoader, LoadedEstimator, ModelManager, ModelManagerTask, OnnxEstimatorLoader,
    RestartObserver, VariantSupport,
};
pub use onnx::{
    ActivationProbe, DepthSession, GraphFocal, GraphSpec, GraphSpecError, OnnxDepthPro2Estimator,
    RawDepth, StageTimings, StateDtype, StateTensorSpec, TensorSession, load_onnx_runtime,
    state_output_name,
};
pub use onnx_error::{OnnxError, OnnxModel};
pub use preprocess::{
    focal_length_from_fov, frame_to_nchw_f32, resize_depth_bilinear, scale_focal_length,
};
pub use remote::{
    ByteStream, Download, HUGGING_FACE_ENDPOINT, HfModelSource, ModelSource, RemoteError,
    RemoteFile, RemoteRevision,
};
pub use reqwest::Url;
pub use revision::{Commit, InvalidCommit, InvalidDigest, Sha256Digest};
pub use shared_tensor::SharedTensor;
pub use store::{
    KnownModelSpec, ModelCache, ModelStoreError, OsStagingStorage, ProgressFn, RefreshOutcome,
    StagingFile, StagingMode, StagingStorage, builtin_model_specs, default_compiled_model_dir,
    default_model_cache_dir, is_disk_full_error,
};
pub use variant::{
    CONVERSION_VERSION, CheckEnvironment, VariantCheck, VariantKind, VariantMaker, VariantOutcome,
    VariantSpeed,
};
