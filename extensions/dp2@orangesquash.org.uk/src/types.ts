// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

export interface DimensionsInfo {
  width: number;
  height: number;
}

export type EffectGroup = "background" | "scene" | "depth_view";

export interface ParameterChoice {
  value: string;
  label: string;
}

/** One parameter that an effect accepts, as `ListEffects` describes it. */
export interface EffectParameter {
  key: string;
  label: string;
  default: string;
  kind: "choice" | "toggle";
  /** The values to offer for a choice. The list is empty for a toggle. */
  choices: ParameterChoice[];
}

export interface EffectInfo {
  id: string;
  name: string;
  description: string;
  requires_depth: boolean;
  group?: EffectGroup | null;
  parameters: EffectParameter[];
}

export interface DepthRange {
  min_meters: number;
  max_meters: number;
}

export interface DepthMapSettings {
  colormap: string;
  range?: DepthRange | null;
  invert: boolean;
}

/**
 * The settings of an effect. The depth map takes `depth_map`, and every other
 * effect except passthrough takes `parameters`.
 */
export interface EffectSettings {
  id: string;
  depth_map?: DepthMapSettings | null;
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

/**
 * Whether the daemon may download models. `off` is the user's choice and
 * `SetDownloadsAllowed` can change it; `locked` cannot be changed.
 */
export type DownloadPolicy = "allowed" | "off" | "locked";

/** The reply to `ListModels`, and each update from `WatchModels`. */
export interface ModelsReply {
  models: ModelInfo[];
  downloads: DownloadPolicy;
  jobs?: ModelJob[];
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

export type JobKind = "select_model" | "download_model" | "refresh_models";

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
  | "stopped"
  | "waiting_for_source"
  | "waiting_for_model"
  | "streaming"
  | "exited";

export type ExecutionProvider =
  "cpu" | "cuda" | "migraphx" | "openvino" | "webgpu" | "coreml";

export type ComputeDevice = "cpu" | "gpu" | "unknown";

export interface AcceleratorInfo {
  provider: ExecutionProvider;
  device: ComputeDevice;
}

export interface StatusSnapshot {
  state: CameraState;
  /** The source that the daemon reads, once one has been selected and opened. */
  source_name?: string | null;
  source_description?: string | null;
  sink_name: string;
  sink_description: string;
  active_effect: EffectSettings;
  active_model?: string | null;
  /** What runs the active model, once a model is installed. */
  accelerator?: AcceleratorInfo | null;
  frames_processed: number;
  frames_dropped: number;
  current_fps?: number | null;
  /** The source's nominal frame rate, while frames arrive and once known. */
  input_fps?: number | null;
  last_inference_ms?: number | null;
  last_effect_ms?: number | null;
  last_focal_length_px?: number | null;
  frame_dimensions?: DimensionsInfo | null;
  frame_error?: string | null;
  source_error?: string | null;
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
