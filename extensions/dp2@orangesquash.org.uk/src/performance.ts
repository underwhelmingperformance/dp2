// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type {
  ExecutionProvider,
  ModelId,
  ModelInfo,
  StatusSnapshot,
} from "./generated/wire.js";
import type { DaemonState } from "./state.js";
import { loadingModel } from "./views.js";

/**
 * Depth estimation keeps up when it finishes depth maps for at least this
 * share of the frames that arrive.
 */
const KEEPS_UP = 0.6;

/** What the performance warning suggests after saying how fast depth runs. */
export type PerformanceHint =
  | "graphics_card"
  | "smaller_model_or_steady_depth"
  | "smaller_model"
  | "steady_depth"
  | "faster_graphics_card";

/** A button that the performance warning offers. */
export type PerformanceAction =
  | { kind: "use_small"; model: ModelId }
  | { kind: "get_small" }
  | { kind: "turn_off_steady_depth" };

export interface PerformanceWarning {
  problem: "on_cpu" | "cannot_keep_up";
  provider: ExecutionProvider;
  /** The depth maps that depth estimation finishes each second. */
  processingFps: number;
  /** The frames that arrive from the input each second. */
  inputFps: number;
  sourceIsVideo: boolean;
  hint: PerformanceHint;
  actions: PerformanceAction[];
}

/**
 * Returns the warning to show while an effect that needs depth streams, and
 * depth runs on the CPU or finishes depth maps for less than 60% of the
 * frames that arrive. A smaller model is suggested only while the Base model
 * is active, and turning off Steady Depth only while it is on.
 */
export function performanceWarning(
  state: DaemonState,
): PerformanceWarning | null {
  const slow = slowness(state);
  if (slow === null) {
    return null;
  }
  const models = state.models?.models ?? [];
  const active = models.find((model) => model.id === slow.status.active_model);
  const baseActive = active?.tier === "base";
  const steadyOn = active?.streaming === true;
  return {
    problem: slow.onCpu ? "on_cpu" : "cannot_keep_up",
    provider: slow.provider,
    processingFps: slow.processingFps,
    inputFps: slow.inputFps,
    sourceIsVideo: state.sources.some(
      (source) =>
        source.name === slow.status.source_name && source.is_imported_video,
    ),
    hint: hintFor(slow.onCpu, baseActive, steadyOn),
    actions: warningActions(models, baseActive, steadyOn),
  };
}

interface Slowness {
  status: StatusSnapshot;
  onCpu: boolean;
  provider: ExecutionProvider;
  processingFps: number;
  inputFps: number;
}

/**
 * Returns how depth estimation is slow while an effect that needs depth
 * streams, or null when it keeps up on a GPU or nothing needs depth. While
 * the model loads, depth has no speed to judge.
 */
function slowness(state: DaemonState): Slowness | null {
  const status = state.status;
  if (
    status?.state !== "streaming" ||
    status.accelerator === null ||
    loadingModel(state)
  ) {
    return null;
  }
  const effect = state.effects.find(
    (candidate) => candidate.id === status.active_effect.id,
  );
  const processingFps = status.depth_fps;
  // The output does not wait for depth, so it runs at the rate at which
  // frames arrive. That rate can be far below the negotiated rate, as when
  // a camera's privacy shutter is closed.
  const inputFps = status.current_fps;
  if (
    effect?.requires_depth !== true ||
    processingFps === null ||
    inputFps === null
  ) {
    return null;
  }
  const onCpu = status.accelerator.device === "cpu";
  if (!onCpu && processingFps >= KEEPS_UP * inputFps) {
    return null;
  }
  return {
    status,
    onCpu,
    provider: status.accelerator.provider,
    processingFps,
    inputFps,
  };
}

function warningActions(
  models: readonly ModelInfo[],
  baseActive: boolean,
  steadyOn: boolean,
): PerformanceAction[] {
  const actions: PerformanceAction[] = [];
  if (baseActive) {
    const small = models.find(
      (model) =>
        model.tier === "small" &&
        model.streaming === steadyOn &&
        model.state === "local",
    );
    actions.push(
      small === undefined
        ? { kind: "get_small" }
        : { kind: "use_small", model: small.id },
    );
  }
  if (steadyOn) {
    actions.push({ kind: "turn_off_steady_depth" });
  }
  return actions;
}

function hintFor(
  onCpu: boolean,
  baseActive: boolean,
  steadyOn: boolean,
): PerformanceHint {
  if (onCpu) {
    return "graphics_card";
  }
  if (baseActive) {
    return steadyOn ? "smaller_model_or_steady_depth" : "smaller_model";
  }
  return steadyOn ? "steady_depth" : "faster_graphics_card";
}
