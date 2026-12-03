// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_varlink::{
    CameraStateInfo, ComputeDeviceInfo, EffectInfo, ExecutionProviderInfo, JobKindInfo,
    JobStageInfo, JobStateInfo, ModelJobInfo, StatusSnapshot,
};

use crate::models::{ModelSize, ModelsView, SizeState};

/// Depth estimation keeps up when it finishes depth maps for at least this
/// share of the frames that arrive.
const KEEPS_UP: f64 = 0.6;

/// Why depth estimation is slow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PerformanceProblem {
    /// Depth runs on the CPU and processes too few frames.
    OnCpu,
    /// Depth runs on a GPU or an unknown device and processes too few
    /// frames.
    CannotKeepUp,
}

/// What the warning suggests, after saying how fast depth runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PerformanceHint {
    /// A supported graphics card would be much faster.
    GraphicsCard,
    /// A smaller model or turning off Steady Depth would help.
    SmallerModelOrSteadyDepth,
    /// A smaller model would help.
    SmallerModel,
    /// Turning off Steady Depth would help.
    SteadyDepth,
    /// A faster graphics card would help.
    FasterGraphicsCard,
}

/// A button that the warning offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PerformanceAction {
    /// Switch to the downloaded Small model.
    UseSmall,
    /// Open the Models page to download the Small model.
    GetSmall,
    /// Turn off Steady Depth.
    TurnOffSteadyDepth,
}

/// The warning under the previews.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PerformanceWarning {
    /// Why depth estimation is slow.
    pub(crate) problem: PerformanceProblem,
    /// The execution provider that runs the model.
    pub(crate) provider: ExecutionProviderInfo,
    /// The depth maps that depth estimation finishes each second.
    pub(crate) processing_fps: f64,
    /// The frames that arrive from the input each second.
    pub(crate) input_fps: f64,
    /// Whether the input is a video file, as opposed to a camera.
    pub(crate) source_is_video: bool,
    /// What the warning suggests.
    pub(crate) hint: PerformanceHint,
    /// The buttons that the warning offers.
    pub(crate) actions: Vec<PerformanceAction>,
}

/// Whether `status`'s effect needs depth.
fn needs_depth(status: &StatusSnapshot, effects: &[EffectInfo]) -> bool {
    effects
        .iter()
        .any(|effect| effect.id == status.active_effect.id && effect.requires_depth)
}

/// Whether the active effect has no depth because its model is loading.
/// While the camera waits for a model, a job that selects the model or
/// starts its process loads it. While the camera streams, only a job that
/// starts the process again leaves the effect without depth: a job that
/// selects another model runs beside the model in use.
pub(crate) fn loading_model(
    status: &StatusSnapshot,
    effects: &[EffectInfo],
    jobs: &[ModelJobInfo],
) -> bool {
    match status.state {
        CameraStateInfo::WaitingForModel => jobs.iter().any(|job| {
            job.state == JobStateInfo::Running
                && job.stage.map_or(
                    matches!(
                        job.kind,
                        JobKindInfo::SelectModel | JobKindInfo::RestartModel
                    ),
                    |stage| stage == JobStageInfo::Preparing,
                )
        }),
        CameraStateInfo::Streaming => {
            needs_depth(status, effects)
                && jobs.iter().any(|job| {
                    job.kind == JobKindInfo::RestartModel && job.state == JobStateInfo::Running
                })
        }
        CameraStateInfo::Stopped
        | CameraStateInfo::Standby
        | CameraStateInfo::WaitingForSource
        | CameraStateInfo::Exited => false,
    }
}

/// Returns the warning to show while an effect that needs depth streams, and
/// depth processes less than [`KEEPS_UP`] of the input's frames. A smaller
/// model is suggested only while the Base model is active, and turning off
/// Steady Depth only while it is on and no switch is pending.
pub(crate) fn performance_warning(
    status: &StatusSnapshot,
    effects: &[EffectInfo],
    models: &ModelsView,
    source_is_video: bool,
) -> Option<PerformanceWarning> {
    if status.state != CameraStateInfo::Streaming {
        return None;
    }
    if !needs_depth(status, effects) {
        return None;
    }
    let accelerator = status.accelerator?;
    let processing_fps = status.depth_fps?;
    // The output does not wait for depth, so it runs at the rate at which
    // frames arrive. That rate can be far below the negotiated rate, as
    // when a camera's privacy shutter is closed.
    let input_fps = status.current_fps?;

    if processing_fps >= KEEPS_UP * input_fps {
        return None;
    }

    let problem = match accelerator.device {
        ComputeDeviceInfo::Cpu => PerformanceProblem::OnCpu,
        ComputeDeviceInfo::Gpu | ComputeDeviceInfo::Unknown => PerformanceProblem::CannotKeepUp,
    };

    let base_active = models.active == Some(ModelSize::Base);
    let steady_on = models.steady.running && models.steady.job.is_none();
    let hint = match (problem, base_active, steady_on) {
        (PerformanceProblem::OnCpu, _, _) => PerformanceHint::GraphicsCard,
        (PerformanceProblem::CannotKeepUp, true, true) => {
            PerformanceHint::SmallerModelOrSteadyDepth
        }
        (PerformanceProblem::CannotKeepUp, true, false) => PerformanceHint::SmallerModel,
        (PerformanceProblem::CannotKeepUp, false, true) => PerformanceHint::SteadyDepth,
        (PerformanceProblem::CannotKeepUp, false, false) => PerformanceHint::FasterGraphicsCard,
    };

    let mut actions = Vec::new();
    if base_active {
        let small_downloaded = models
            .size(ModelSize::Small)
            .is_some_and(|row| row.state == SizeState::Local);
        actions.push(if small_downloaded {
            PerformanceAction::UseSmall
        } else {
            PerformanceAction::GetSmall
        });
    }
    if steady_on {
        actions.push(PerformanceAction::TurnOffSteadyDepth);
    }

    Some(PerformanceWarning {
        problem,
        provider: accelerator.provider,
        processing_fps,
        input_fps,
        source_is_video,
        hint,
        actions,
    })
}

#[cfg(test)]
mod tests {
    use dp2_varlink::AcceleratorInfo;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::testing::{catalogue, effects, job, status};

    /// A streaming status in which frames arrive at 30 frames per second and
    /// depth maps finish `depth_fps` times a second on `device`.
    fn streaming(device: ComputeDeviceInfo, depth_fps: f64) -> StatusSnapshot {
        arriving(device, 30.0, depth_fps)
    }

    /// A streaming status in which frames arrive at `frames_fps` from a
    /// camera that negotiated 30 frames per second, and depth maps finish
    /// `depth_fps` times a second on `device`.
    fn arriving(device: ComputeDeviceInfo, frames_fps: f64, depth_fps: f64) -> StatusSnapshot {
        let mut status = status();
        status.state = CameraStateInfo::Streaming;
        status.active_effect.id = "background-blur".into();
        status.accelerator = Some(AcceleratorInfo {
            provider: match device {
                ComputeDeviceInfo::Cpu => ExecutionProviderInfo::Cpu,
                ComputeDeviceInfo::Gpu => ExecutionProviderInfo::Migraphx,
                ComputeDeviceInfo::Unknown => ExecutionProviderInfo::CoreMl,
            },
            device,
        });
        status.current_fps = Some(frames_fps);
        status.depth_fps = Some(depth_fps);
        status.input_fps = Some(30.0);
        status
    }

    /// While the camera waits for a model, a job that selects the model or
    /// starts its process loads it. While the camera streams, a job that
    /// selects another model runs beside the model in use.
    #[rstest]
    #[case::waiting_while_the_model_is_selected(
        CameraStateInfo::WaitingForModel,
        Some(JobKindInfo::SelectModel),
        true
    )]
    #[case::waiting_with_no_job(CameraStateInfo::WaitingForModel, None, false)]
    #[case::streaming_while_the_process_starts_again(
        CameraStateInfo::Streaming,
        Some(JobKindInfo::RestartModel),
        true
    )]
    #[case::streaming_while_another_model_is_selected(
        CameraStateInfo::Streaming,
        Some(JobKindInfo::SelectModel),
        false
    )]
    #[case::on_standby(CameraStateInfo::Standby, Some(JobKindInfo::RestartModel), false)]
    fn the_notice_says_when_the_effect_waits_for_its_model(
        #[case] state: CameraStateInfo,
        #[case] running: Option<JobKindInfo>,
        #[case] expected: bool,
    ) {
        let mut status = streaming(ComputeDeviceInfo::Gpu, 25.0);
        status.state = state;
        let jobs: Vec<ModelJobInfo> = running
            .into_iter()
            .map(|kind| job(1, kind, "s-stream4", None))
            .collect();

        assert_eq!(loading_model(&status, &effects(), &jobs), expected);
    }

    #[test]
    fn a_camera_that_slows_down_does_not_warn_while_depth_keeps_up() {
        let models = ModelsView::new(&catalogue(&["s-stream4"]), Some("s-stream4"));
        // A camera with its privacy shutter closed sends a placeholder at
        // about a third of its negotiated rate.
        let status = arriving(ComputeDeviceInfo::Gpu, 9.6, 9.6);

        assert_eq!(
            performance_warning(&status, &effects(), &models, false),
            None
        );
    }

    #[rstest]
    #[case::fast_gpu(ComputeDeviceInfo::Gpu, 25.0, None)]
    #[case::slow_gpu(ComputeDeviceInfo::Gpu, 17.0, Some(PerformanceProblem::CannotKeepUp))]
    #[case::fast_cpu(ComputeDeviceInfo::Cpu, 29.0, None)]
    #[case::slow_cpu(ComputeDeviceInfo::Cpu, 17.0, Some(PerformanceProblem::OnCpu))]
    #[case::unknown_device_keeping_up(ComputeDeviceInfo::Unknown, 18.0, None)]
    fn the_warning_appears_below_sixty_percent_of_the_frames(
        #[case] device: ComputeDeviceInfo,
        #[case] fps: f64,
        #[case] expected: Option<PerformanceProblem>,
    ) {
        let models = ModelsView::new(&catalogue(&["s-stream4"]), Some("s-stream4"));

        let warning = performance_warning(&streaming(device, fps), &effects(), &models, false);

        assert_eq!(warning.map(|warning| warning.problem), expected);
    }

    #[test]
    fn small_is_never_suggested_while_small_is_active() {
        let models = ModelsView::new(&catalogue(&["s-stream4"]), Some("s-stream4"));

        let warning = performance_warning(
            &streaming(ComputeDeviceInfo::Gpu, 10.0),
            &effects(),
            &models,
            true,
        );

        assert_eq!(
            warning,
            Some(PerformanceWarning {
                problem: PerformanceProblem::CannotKeepUp,
                provider: ExecutionProviderInfo::Migraphx,
                processing_fps: 10.0,
                input_fps: 30.0,
                source_is_video: true,
                hint: PerformanceHint::SteadyDepth,
                actions: vec![PerformanceAction::TurnOffSteadyDepth],
            })
        );
    }

    #[rstest]
    #[case::small_downloaded(&["s", "b"], PerformanceAction::UseSmall)]
    #[case::small_not_downloaded(&["b"], PerformanceAction::GetSmall)]
    fn base_offers_small(#[case] local: &[&str], #[case] action: PerformanceAction) {
        let models = ModelsView::new(&catalogue(local), Some("b"));

        let warning = performance_warning(
            &streaming(ComputeDeviceInfo::Gpu, 10.0),
            &effects(),
            &models,
            false,
        );

        assert_eq!(
            warning.map(|warning| (warning.hint, warning.actions)),
            Some((PerformanceHint::SmallerModel, vec![action]))
        );
    }

    #[test]
    fn effects_without_depth_never_warn() {
        let models = ModelsView::new(&catalogue(&["s"]), Some("s"));
        let mut status = streaming(ComputeDeviceInfo::Cpu, 2.0);
        status.active_effect.id = "passthrough".into();

        assert_eq!(
            performance_warning(&status, &effects(), &models, false),
            None
        );
    }
}
