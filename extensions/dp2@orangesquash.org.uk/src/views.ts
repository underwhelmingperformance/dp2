// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type {
  EffectGroup,
  EffectId,
  EffectInfo,
  ExecutionProvider,
  ModelId,
  ModelInfo,
  StatusSnapshot,
} from "./generated/wire.js";
import { PASSTHROUGH } from "./ids.js";
import type { JobLedger } from "./jobLedger.js";
import type { DaemonState, ModelsState } from "./state.js";

/** Depth estimation keeps up when it processes at least this share of the input's frames. */
const KEEPS_UP = 0.6;

/** What the toggle's subtitle says. The Shell layer turns it into text. */
export type ToggleSubtitle =
  | { kind: "off" }
  | { kind: "choose_input" }
  | { kind: "waiting_for_model" }
  | { kind: "no_effect" }
  | { kind: "effect"; name: string };

export interface ToggleView {
  /** Whether the camera is on. */
  checked: boolean;
  subtitle: ToggleSubtitle;
}

/** Returns the Depth Camera toggle's state. */
export function toggleView(state: DaemonState): ToggleView {
  const camera = state.status?.state;
  if (camera === undefined || camera === "stopped" || camera === "exited") {
    return { checked: false, subtitle: { kind: "off" } };
  }
  if (camera === "waiting_for_source") {
    return { checked: true, subtitle: { kind: "choose_input" } };
  }
  if (camera === "waiting_for_model") {
    return { checked: true, subtitle: { kind: "waiting_for_model" } };
  }
  const id = state.status?.active_effect.id;
  if (id === undefined || id === PASSTHROUGH) {
    return { checked: true, subtitle: { kind: "no_effect" } };
  }
  const name = state.effects.find((effect) => effect.id === id)?.name ?? id;
  return { checked: true, subtitle: { kind: "effect", name } };
}

export interface IndicatorView {
  visible: boolean;
  /** Whether the camera publishes video. */
  streaming: boolean;
  /** The running download's progress, or null when none runs. */
  download: { fraction: number | null } | null;
  /** Whether a download failed and the user has not seen it. */
  failed: boolean;
}

/** Returns the top-bar indicator's state. */
export function indicatorView(
  state: DaemonState,
  ledger: JobLedger,
): IndicatorView {
  const streaming = state.status?.state === "streaming";
  const download =
    ledger.download === null ? null : { fraction: ledger.download.fraction };
  const failed = ledger.failed && download === null;
  return {
    visible: streaming || download !== null || failed,
    streaming,
    download,
    failed,
  };
}

/** Effects in one group of the menu, in the daemon's order. */
export interface EffectGroupView {
  group: EffectGroup | null;
  effects: EffectInfo[];
}

/** What the guided setup's download button does now. */
export type SetupDownload =
  | { kind: "ready"; model: ModelId }
  | { kind: "downloading"; fraction: number | null }
  | { kind: "failed"; model: ModelId }
  | { kind: "downloads_off" };

/**
 * The menu's main section: the guided setup while no model is downloaded,
 * otherwise the effects. Effects that need depth are unavailable until a
 * model is active.
 */
export type MenuBody =
  | { kind: "setup"; download: SetupDownload }
  | {
      kind: "effects";
      groups: EffectGroupView[];
      active: EffectId | null;
      depthAvailable: boolean;
    };

const GROUP_ORDER: readonly (EffectGroup | null)[] = [
  "background",
  "scene",
  "depth_view",
  null,
];

function isSized(model: ModelInfo): boolean {
  return model.tier === "small" || model.tier === "base";
}

/** Returns the menu's main section, once the daemon has reported its models. */
export function menuBody(
  state: DaemonState,
  ledger: JobLedger,
): MenuBody | null {
  const models = state.models;
  if (models === null) {
    return null;
  }
  if (
    !models.models.some((model) => isSized(model) && model.state === "local")
  ) {
    return { kind: "setup", download: setupDownload(models, ledger) };
  }
  const groups = GROUP_ORDER.map((group) => ({
    group,
    effects: state.effects.filter((effect) => effect.group === group),
  })).filter((view) => view.effects.length > 0);
  return {
    kind: "effects",
    groups,
    active: state.status?.active_effect.id ?? null,
    depthAvailable: (state.status?.active_model ?? null) !== null,
  };
}

/** The guided setup downloads Small with Steady Depth, the default setting. */
function setupDownload(models: ModelsState, ledger: JobLedger): SetupDownload {
  const download = ledger.download;
  if (download !== null) {
    return { kind: "downloading", fraction: download.fraction };
  }
  const small = models.models.filter((model) => model.tier === "small");
  const target = small.find((model) => model.streaming) ?? small[0];
  if (models.downloads !== "allowed" || target === undefined) {
    return { kind: "downloads_off" };
  }
  if (target.last_job?.result === "failed") {
    return { kind: "failed", model: target.id };
  }
  return { kind: "ready", model: target.id };
}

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
  processingFps: number;
  inputFps: number;
  sourceIsVideo: boolean;
  hint: PerformanceHint;
  actions: PerformanceAction[];
}

/**
 * Returns the warning to show while an effect that needs depth streams, and
 * depth runs on the CPU or processes less than 60% of the input's frames. A
 * smaller model is suggested only while the Base model is active, and
 * turning off Steady Depth only while it is on.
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
 * streams, or null when it keeps up on a GPU or nothing needs depth.
 */
function slowness(state: DaemonState): Slowness | null {
  const status = state.status;
  if (status?.state !== "streaming" || status.accelerator === null) {
    return null;
  }
  const effect = state.effects.find(
    (candidate) => candidate.id === status.active_effect.id,
  );
  const processingFps = status.current_fps;
  const inputFps = status.input_fps;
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
