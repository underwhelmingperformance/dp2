// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Fixtures shared by the unit tests of this crate.

use dp2_varlink::{
    CameraStateInfo, DownloadPolicyInfo, EffectGroupInfo, EffectInfo, EffectSettings, JobKindInfo,
    JobStateInfo, ModelInfo, ModelJobInfo, ModelStateInfo, ModelTierInfo, ModelsStateReply,
    PreviewFrameInfo, StatusSnapshot,
};

/// A stopped camera with no model and no effect.
pub(crate) fn status() -> StatusSnapshot {
    StatusSnapshot {
        state: CameraStateInfo::Stopped,
        camera_discovery_issue: None,
        source_name: None,
        source_description: None,
        sink_name: "dp2-depth".into(),
        sink_description: "Depth Camera".into(),
        active_effect: EffectSettings {
            id: "passthrough".into(),
            depth_map: None,
            parameters: None,
        },
        active_model: None,
        accelerator: None,
        frames_processed: 0,
        frames_dropped: 0,
        current_fps: None,
        depth_fps: None,
        input_fps: None,
        input_format: None,
        last_inference_ms: None,
        depth_age_ms: None,
        last_effect_ms: None,
        last_focal_length_px: None,
        frame_dimensions: None,
        frame_error: None,
        source_error: None,
        motion_compensation: false,
        standby_after_seconds: Some(10),
        release_model_after_seconds: Some(300),
    }
}

/// A one-pixel preview frame with sequence number `sequence`.
pub(crate) fn frame(sequence: u64) -> PreviewFrameInfo {
    PreviewFrameInfo {
        width: 1,
        height: 1,
        sequence,
        rgba_base64: "AAAA/w==".into(),
    }
}

/// The built-in catalogue, with the models in `local` downloaded.
pub(crate) fn catalogue(local: &[&str]) -> ModelsStateReply {
    let model = |id: &str, tier, streaming| ModelInfo {
        id: id.into(),
        name: format!("Depth Pro 2 {id}"),
        description: String::new(),
        size_label: String::new(),
        tier,
        streaming,
        state: if local.contains(&id) {
            ModelStateInfo::Local
        } else {
            ModelStateInfo::Remote
        },
        job_id: None,
        last_job: None,
        removable: local.contains(&id),
    };
    ModelsStateReply {
        models: vec![
            model("s", ModelTierInfo::Small, false),
            model("s-stream4", ModelTierInfo::Small, true),
            model("b", ModelTierInfo::Base, false),
            model("b-stream4", ModelTierInfo::Base, true),
        ],
        jobs: Vec::new(),
        downloads: DownloadPolicyInfo::Allowed,
    }
}

/// A running job of `kind` for `model` with download `progress` in bytes.
pub(crate) fn job(
    id: u64,
    kind: JobKindInfo,
    model: &str,
    progress: Option<(u64, u64)>,
) -> ModelJobInfo {
    ModelJobInfo {
        id,
        kind,
        model: Some(model.into()),
        state: JobStateInfo::Running,
        stage: None,
        result: None,
        received_bytes: progress.map(|(received, _)| received),
        total_bytes: progress.map(|(_, total)| total),
        message: None,
        refresh_results: Vec::new(),
    }
}

/// A background effect that needs depth, the depth map and No Effect.
pub(crate) fn effects() -> Vec<EffectInfo> {
    let effect = |id: &str, group, requires_depth| EffectInfo {
        id: id.into(),
        name: id.into(),
        description: String::new(),
        requires_depth,
        group,
        parameters: Vec::new(),
    };
    vec![
        effect("background-blur", Some(EffectGroupInfo::Background), true),
        effect("depth-map", Some(EffectGroupInfo::DepthView), true),
        effect("passthrough", None, false),
    ]
}
