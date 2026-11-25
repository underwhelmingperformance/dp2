// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type {
  ModelCatalogInfo,
  ModelInfo,
  ModelJob,
  ModelJobOutcome,
  StatusSnapshot,
} from "../src/types.js";

/** A local Small model, with `overrides`. */
export function model(overrides: Partial<ModelInfo> = {}): ModelInfo {
  return {
    id: "s",
    name: "Depth Pro 2 S",
    description: "Fast model",
    size_label: "24M",
    tier: "small",
    streaming: false,
    state: "local",
    job_id: null,
    last_job: null,
    removable: false,
    ...overrides,
  };
}

/** A running selection job for model s, with `overrides`. */
export function job(overrides: Partial<ModelJob> = {}): ModelJob {
  return {
    id: 7,
    kind: "select_model",
    model: "s",
    state: "running",
    result: null,
    received_bytes: null,
    total_bytes: null,
    message: null,
    refresh_results: [],
    ...overrides,
  };
}

/** The outcome of a selection job `id` that failed with `message`. */
export function failedSelection(id: number, message: string): ModelJobOutcome {
  return { job_id: id, kind: "select_model", result: "failed", message };
}

export function catalog(
  models: ModelInfo[],
  downloadsEnabled = true,
): ModelCatalogInfo {
  return { models, downloads_enabled: downloadsEnabled };
}

/** A streaming daemon with no source, with `overrides`. */
export function status(overrides: Partial<StatusSnapshot>): StatusSnapshot {
  return {
    running: true,
    state: "streaming",
    frames_dropped: 0,
    source_name: "none",
    source_description: "No video source selected",
    sink_name: "dp2-depth",
    sink_description: "Depth Pro 2 Camera",
    active_effect: { id: "depth-map" },
    frames_processed: 0,
    ...overrides,
  };
}
