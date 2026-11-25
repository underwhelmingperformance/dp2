// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

export interface DimensionsInfo {
  width: number;
  height: number;
}

export interface EffectInfo {
  id: string;
  name: string;
  description: string;
  requires_depth: boolean;
}

export interface EffectSettings {
  id: string;
  colormap?: string | null;
  min_depth_meters?: number | null;
  max_depth_meters?: number | null;
  invert?: boolean | null;
  parameters?: Record<string, string> | null;
}

export interface SourceDeviceInfo {
  name: string;
  description: string;
  is_imported_video: boolean;
  video_path?: string | null;
}

export interface SourceReply {
  name: string;
  description: string;
}

export type ModelTier = "small" | "base" | "large" | "huge" | "custom";

export type ModelState = "local" | "remote";

export interface ModelInfo {
  id: string;
  name: string;
  description: string;
  size_label: string;
  tier: ModelTier;
  streaming: boolean;
  state: ModelState;
  job_id?: number | null;
  last_job?: ModelJobOutcome | null;
  removable: boolean;
}

/** The models that `ListModels` returns, and whether downloads are possible. */
export interface ModelCatalogInfo {
  models: ModelInfo[];
  downloads_enabled: boolean;
}

export type RefreshStatus =
  "updated" | "up_to_date" | "fallback_cached" | "failed";

export interface ModelRefreshInfo {
  id: string;
  status: RefreshStatus;
  message?: string | null;
}

export type JobKind = "select_model" | "refresh_models";

/** How the most recent job for a model ended. */
export interface ModelJobOutcome {
  job_id: number;
  kind: JobKind;
  result: JobResult;
  refresh_status?: RefreshStatus | null;
  message?: string | null;
}
export type JobState = "waiting" | "running" | "finished";
export type JobResult = "done" | "failed" | "canceled";

export interface ModelJob {
  id: number;
  kind: JobKind;
  model?: string | null;
  state: JobState;
  result?: JobResult | null;
  received_bytes?: number | null;
  total_bytes?: number | null;
  message?: string | null;
  refresh_results: ModelRefreshInfo[];
}

export interface PreviewFrameInfo {
  width: number;
  height: number;
  sequence: number;
  rgba_base64: string;
}

export type CameraState =
  "stopped" | "waiting_for_source" | "waiting_for_model" | "streaming";

export interface StatusSnapshot {
  running: boolean;
  state: CameraState;
  source_name: string;
  source_description: string;
  sink_name: string;
  sink_description: string;
  active_effect: EffectSettings;
  active_model?: string | null;
  frames_processed: number;
  frames_dropped: number;
  current_fps?: number | null;
  last_inference_ms?: number | null;
  last_effect_ms?: number | null;
  last_focal_length_px?: number | null;
  frame_dimensions?: DimensionsInfo | null;
  frame_error?: string | null;
}

export interface ChoiceOption {
  id: string;
  label: string;
}

export interface DaemonSnapshot {
  status: StatusSnapshot;
  effects: EffectInfo[];
  sources: SourceDeviceInfo[];
  catalog: ModelCatalogInfo;
  jobs: ModelJob[];
}

/**
 * Returns a note for the Effect submenu's label while the camera waits for a
 * depth model: "Waiting for Model" while a model is being loaded, "Needs a
 * Model" when none is, and null otherwise.
 */
export function effectWaitNote(
  status: StatusSnapshot,
  jobs: readonly ModelJob[],
): string | null {
  if (status.state !== "waiting_for_model") {
    return null;
  }
  return jobs.some((job) => job.kind === "select_model")
    ? "Waiting for Model"
    : "Needs a Model";
}

/**
 * Returns the suffix for a model's menu label: download progress while a job
 * for the model runs, "Download" for a model that is not on disk yet ("Not
 * Downloaded" when downloads are disabled), "Failed" when the most recent job
 * for the model failed, and nothing for a local model.
 */
export function modelStatusSuffix(
  model: ModelInfo,
  jobs: readonly ModelJob[],
  downloadsEnabled: boolean,
): string {
  const job = jobs.find((candidate) => candidate.id === model.job_id);
  if (job) {
    const received = job.received_bytes ?? 0;
    const total = job.total_bytes ?? 0;
    if (job.state === "running" && total > 0) {
      return ` · ${Math.floor((received / total) * 100)}%`;
    }
    return job.state === "waiting" ? " · Queued" : " · Loading";
  }
  if (model.state === "remote" && !downloadsEnabled) {
    return " · Not Downloaded";
  }
  const outcome = model.last_job;
  if (outcome?.result === "failed") {
    return model.state === "remote" ? " · Download Failed" : " · Failed";
  }
  if (
    outcome?.refresh_status === "failed" ||
    outcome?.refresh_status === "fallback_cached"
  ) {
    return " · Update Failed";
  }
  return model.state === "remote" ? " · Download" : "";
}

/**
 * Rebuilds the finished job `id` from the outcomes that it left on the models,
 * for a job that finished while nothing followed it. Returns null if no model
 * has an outcome of that job.
 */
export function jobFromOutcomes(
  id: number,
  models: readonly ModelInfo[],
): ModelJob | null {
  const touched = models.flatMap((model) =>
    model.last_job?.job_id === id ? [{ model, outcome: model.last_job }] : [],
  );
  const first = touched[0];
  if (!first) {
    return null;
  }
  const refresh = first.outcome.kind === "refresh_models";
  return {
    id,
    kind: first.outcome.kind,
    model: refresh ? null : first.model.id,
    state: "finished",
    result: first.outcome.result,
    received_bytes: null,
    total_bytes: null,
    message: refresh ? null : (first.outcome.message ?? null),
    refresh_results: refresh
      ? touched.map(({ model, outcome }) => ({
          id: model.id,
          status: outcome.refresh_status ?? "failed",
          message: outcome.message ?? null,
        }))
      : [],
  };
}

/**
 * Given a finished model job, returns a one-line description for a
 * notification, or null when the job succeeded with nothing to report.
 */
export function describeFinishedJob(job: ModelJob): string | null {
  if (job.result === "failed") {
    return job.message ?? "The model job failed.";
  }
  if (job.result === "canceled" || job.kind !== "refresh_models") {
    return null;
  }

  const counts = new Map<RefreshStatus, number>();
  for (const result of job.refresh_results) {
    counts.set(result.status, (counts.get(result.status) ?? 0) + 1);
  }
  const parts: string[] = [];
  const updated = counts.get("updated") ?? 0;
  if (updated > 0) {
    parts.push(`${updated} updated`);
  }
  const kept = counts.get("fallback_cached") ?? 0;
  if (kept > 0) {
    parts.push(`${kept} kept the cached copy`);
  }
  const failed = counts.get("failed") ?? 0;
  if (failed > 0) {
    parts.push(`${failed} failed`);
  }
  if (parts.length === 0) {
    return "All cached models are up to date.";
  }
  const problems = job.refresh_results
    .filter((result) => result.message)
    .map((result) => `${result.id}: ${result.message}`);
  return [parts.join(", "), ...problems].join("\n");
}

const TIER_NAMES: Record<Exclude<ModelTier, "custom">, string> = {
  small: "Small",
  base: "Base",
  large: "Large",
  huge: "Huge",
};

/**
 * Returns a model's menu label: its tier name, whether it streams, and the
 * parameter count that the daemon reports in `size_label`.
 */
export function modelDisplayLabel(model: ModelInfo): string {
  if (model.tier === "custom") {
    return model.name;
  }
  const suffix = model.streaming ? " · Streaming" : "";
  return `${TIER_NAMES[model.tier]}${suffix} (${model.size_label})`;
}

export function modelIconName(model: ModelInfo): string {
  if (model.streaming) {
    return "dp2-model-stream-symbolic";
  }
  switch (model.tier) {
    case "base":
      return "dp2-model-b-symbolic";
    case "large":
    case "huge":
      return "dp2-model-l-symbolic";
    case "small":
    case "custom":
      return "dp2-model-s-symbolic";
  }
}
