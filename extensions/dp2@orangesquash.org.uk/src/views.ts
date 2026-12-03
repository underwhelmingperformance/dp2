// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type {
  EffectGroup,
  EffectId,
  EffectInfo,
  ModelId,
  ModelInfo,
} from "./generated/wire.js";
import { PASSTHROUGH } from "./ids.js";
import type { JobLedger } from "./jobLedger.js";
import type { DaemonState, ModelsState } from "./state.js";

/** What the toggle's subtitle says. The Shell layer turns it into text. */
export type ToggleSubtitle =
  | { kind: "off" }
  | { kind: "starting" }
  | { kind: "choose_input" }
  | { kind: "no_active_seat" }
  | { kind: "waiting_for_model" }
  | { kind: "loading_model" }
  | { kind: "no_effect" }
  | { kind: "effect"; name: string };

/**
 * Whether the active effect has no depth because its model is loading. While
 * the camera waits for a model, a job that selects the model or starts its
 * process loads it. While the camera streams, only a job that starts the
 * process again leaves the effect without depth: a job that selects another
 * model runs beside the model in use.
 */
export function loadingModel(state: DaemonState): boolean {
  const status = state.status;
  const running = (state.models?.jobs ?? []).filter(
    (job) => job.state === "running",
  );
  if (status?.state === "waiting_for_model") {
    return running.some((job) =>
      job.stage === null
        ? job.kind === "select_model" || job.kind === "restart_model"
        : job.stage === "preparing",
    );
  }
  const needsDepth = state.effects.some(
    (effect) => effect.id === status?.active_effect.id && effect.requires_depth,
  );
  return (
    status?.state === "streaming" &&
    needsDepth &&
    running.some((job) => job.kind === "restart_model")
  );
}

export interface ToggleView {
  /** Whether the camera is on. */
  checked: boolean;
  subtitle: ToggleSubtitle;
}

/** Returns the Depth Camera toggle's state. */
export function toggleView(state: DaemonState): ToggleView {
  if (state.presence === "starting") {
    return { checked: false, subtitle: { kind: "starting" } };
  }
  const camera = state.status?.state;
  if (
    state.status?.camera_discovery_issue === "no_active_seat" &&
    (camera === "stopped" || camera === "waiting_for_source")
  ) {
    return {
      checked: camera === "waiting_for_source",
      subtitle: { kind: "no_active_seat" },
    };
  }
  if (camera === undefined || camera === "stopped" || camera === "exited") {
    return { checked: false, subtitle: { kind: "off" } };
  }
  if (camera === "waiting_for_source") {
    return { checked: true, subtitle: { kind: "choose_input" } };
  }
  if (loadingModel(state)) {
    return { checked: true, subtitle: { kind: "loading_model" } };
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

/**
 * Whether the camera publishes video to applications. While the effect waits
 * for a model, it publishes frames in which the effect has no depth.
 */
export function publishesVideo(state: DaemonState): boolean {
  const camera = state.status?.state;
  return camera === "streaming" || camera === "waiting_for_model";
}

/** What the menu's preview says while it has no frame. */
export type PreviewPlaceholder = "waiting_for_video" | "camera_off";

/**
 * Returns what the menu's preview says while it has no frame. A camera on
 * standby starts when the preview opens, so its video is on the way.
 */
export function previewPlaceholder(state: DaemonState): PreviewPlaceholder {
  return publishesVideo(state) || state.status?.state === "standby"
    ? "waiting_for_video"
    : "camera_off";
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
  const streaming = publishesVideo(state);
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
