// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Varlink control plane (`uk.org.orangesquash.dp2`) for inspecting and
//! modifying a running `dp2` pipeline.

mod client;
mod error;
mod preview_output;
mod service;
mod transport;
mod types;
mod work;

pub use client::Dp2VarlinkClient;
pub use error::{Dp2ServiceError, VarlinkError};
pub use service::{
    INTERFACE_NAME, interface_description, serve_from_systemd_or_socket, serve_on_listener,
    serve_on_socket,
};
pub use types::{
    AcceleratorInfo, AckReply, CameraDiscoveryIssueInfo, CameraStateInfo, ColormapInfo,
    ComputeDeviceInfo, DepthMapSettings, DepthRangeInfo, DimensionsInfo, DownloadPolicyInfo,
    EffectGroupInfo, EffectInfo, EffectParameterInfo, EffectReply, EffectSettings, EffectsReply,
    ExecutionProviderInfo, InputFormatInfo, JobKindInfo, JobReply, JobResultInfo, JobStateInfo,
    JobsReply, ModelInfo, ModelJobInfo, ModelJobOutcomeInfo, ModelRefreshInfo, ModelStateInfo,
    ModelTierInfo, ModelsReply, ModelsStateReply, ParameterChoiceInfo, ParameterKindInfo,
    PreviewFrameInfo, PreviewReply, PreviewStageInfo, PreviewStreamInfo, RefreshStatusInfo,
    SourceDeviceInfo, SourceReply, SourcesReply, StatusReply, StatusSnapshot,
};
