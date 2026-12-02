// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import {
  effectInfo,
  type EffectInfo,
  METHODS,
  type ModelInfo,
  modelInfo,
  type ModelJob,
  modelJob,
  sourceDeviceInfo,
  type SourceDeviceInfo,
  type StatusSnapshot,
  statusSnapshot,
} from "../src/generated/wire.js";
import {
  applyEvent,
  INITIAL_STATE,
  type DaemonState,
  type ModelsState,
} from "../src/state.js";

/** A streaming camera with No Effect, overridden by `fields`. */
export function status(fields: Record<string, unknown> = {}): StatusSnapshot {
  return statusSnapshot.decode(
    {
      state: "streaming",
      source_name: "cam0",
      sink_name: "dp2-depth",
      sink_description: "Depth Camera",
      active_effect: { id: "passthrough" },
      frames_processed: 0,
      frames_dropped: 0,
      motion_compensation: true,
      ...fields,
    },
    "status",
  );
}

/** One of the built-in models: `s`, `s-stream4`, `b` or `b-stream4`. */
export function model(
  id: string,
  fields: Record<string, unknown> = {},
): ModelInfo {
  return modelInfo.decode(
    {
      id,
      name: id,
      description: "",
      size_label: "",
      tier: id.startsWith("s") ? "small" : "base",
      streaming: id.endsWith("stream4"),
      state: "remote",
      removable: false,
      ...fields,
    },
    "model",
  );
}

/** The built-in catalogue, with the ids in `local` downloaded. */
export function catalogue(local: string[] = []): ModelInfo[] {
  return ["s", "s-stream4", "b", "b-stream4"].map((id) =>
    model(id, local.includes(id) ? { state: "local" } : {}),
  );
}

export function job(fields: Record<string, unknown>): ModelJob {
  return modelJob.decode(
    {
      kind: "download_model",
      state: "running",
      refresh_results: [],
      ...fields,
    },
    "job",
  );
}

export function models(
  list: ModelInfo[],
  jobs: ModelJob[] = [],
  downloads = "allowed",
): ModelsState {
  return METHODS.WatchModels.decode(
    { models: list, jobs, downloads },
    "models",
  );
}

export function effect(
  id: string,
  group: string | null,
  requiresDepth: boolean,
): EffectInfo {
  return effectInfo.decode(
    {
      id,
      name: id,
      description: "",
      requires_depth: requiresDepth,
      group,
      parameters: [],
    },
    "effect",
  );
}

export function source(name: string, isVideo = false): SourceDeviceInfo {
  return sourceDeviceInfo.decode(
    { name, description: name, is_imported_video: isVideo },
    "source",
  );
}

export const EFFECTS = [
  effect("background-blur", "background", true),
  effect("depth-map", "depth_view", true),
  effect("passthrough", null, false),
];

/** A running daemon that reported `parts`. */
export function daemon(
  parts: Partial<Omit<DaemonState, "presence">>,
): DaemonState {
  return { ...applyEvent(INITIAL_STATE, { kind: "started" }), ...parts };
}
