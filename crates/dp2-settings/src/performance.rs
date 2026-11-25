// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_varlink::{
    CameraStateInfo, ComputeDeviceInfo, EffectInfo, ExecutionProviderInfo, StatusSnapshot,
};

use crate::{ModelSize, ModelsView, SizeState};

/// Depth estimation keeps up when it processes at least this share of the
/// input's frames.
const KEEPS_UP: f64 = 0.6;

/// Why depth estimation is slow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerformanceProblem {
    /// Depth runs on the CPU.
    OnCpu,
    /// Depth runs on a GPU or an unknown device and processes too few
    /// frames.
    CannotKeepUp,
}

/// What the warning suggests, after saying how fast depth runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerformanceHint {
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
pub enum PerformanceAction {
    /// Switch to the downloaded Small model.
    UseSmall,
    /// Open the Models page to download the Small model.
    GetSmall,
    /// Turn off Steady Depth.
    TurnOffSteadyDepth,
}

/// The warning under the previews.
#[derive(Debug, Clone, PartialEq)]
pub struct PerformanceWarning {
    /// Why depth estimation is slow.
    pub problem: PerformanceProblem,
    /// The execution provider that runs the model.
    pub provider: ExecutionProviderInfo,
    /// The frames that depth estimation processes each second.
    pub processing_fps: f64,
    /// The input's frames per second.
    pub input_fps: f64,
    /// Whether the input is a video file, as opposed to a camera.
    pub source_is_video: bool,
    /// What the warning suggests.
    pub hint: PerformanceHint,
    /// The buttons that the warning offers.
    pub actions: Vec<PerformanceAction>,
}

/// Returns the warning to show while an effect that needs depth streams, and
/// depth runs on the CPU or processes less than [`KEEPS_UP`] of the input's
/// frames. A smaller model is suggested only while the Base model is active,
/// and turning off Steady Depth only while it is on and no switch is pending.
pub(crate) fn performance_warning(
    status: &StatusSnapshot,
    effects: &[EffectInfo],
    models: &ModelsView,
    source_is_video: bool,
) -> Option<PerformanceWarning> {
    if status.state != CameraStateInfo::Streaming {
        return None;
    }
    let needs_depth = effects
        .iter()
        .any(|effect| effect.id == status.active_effect.id && effect.requires_depth);
    if !needs_depth {
        return None;
    }
    let accelerator = status.accelerator?;
    let processing_fps = status.current_fps?;
    let input_fps = status.input_fps?;

    let problem = match accelerator.device {
        ComputeDeviceInfo::Cpu => PerformanceProblem::OnCpu,
        ComputeDeviceInfo::Gpu | ComputeDeviceInfo::Unknown
            if processing_fps < KEEPS_UP * input_fps =>
        {
            PerformanceProblem::CannotKeepUp
        }
        ComputeDeviceInfo::Gpu | ComputeDeviceInfo::Unknown => return None,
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
    use crate::testing::{catalogue, effects, status};

    fn streaming(device: ComputeDeviceInfo, fps: f64) -> StatusSnapshot {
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
        status.current_fps = Some(fps);
        status.input_fps = Some(30.0);
        status
    }

    #[rstest]
    #[case::fast_gpu(ComputeDeviceInfo::Gpu, 25.0, None)]
    #[case::slow_gpu(ComputeDeviceInfo::Gpu, 17.0, Some(PerformanceProblem::CannotKeepUp))]
    #[case::fast_cpu(ComputeDeviceInfo::Cpu, 29.0, Some(PerformanceProblem::OnCpu))]
    #[case::unknown_device_keeping_up(ComputeDeviceInfo::Unknown, 18.0, None)]
    fn the_warning_appears_on_the_cpu_or_below_sixty_percent(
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
