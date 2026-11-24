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

export interface ModelInfo {
  id: string;
  name: string;
  description: string;
  size_label: string;
  tier: ModelTier;
  streaming: boolean;
  available: boolean;
}

export type RefreshStatus =
  "updated" | "up_to_date" | "fallback_cached" | "failed";

export interface ModelRefreshInfo {
  id: string;
  status: RefreshStatus;
  message?: string | null;
}

export interface PreviewFrameInfo {
  width: number;
  height: number;
  sequence: number;
  rgba_base64: string;
}

export interface StatusSnapshot {
  running: boolean;
  source_name: string;
  source_description: string;
  sink_name: string;
  sink_description: string;
  active_effect: EffectSettings;
  active_model?: string | null;
  frames_processed: number;
  current_fps?: number | null;
  last_inference_ms?: number | null;
  last_effect_ms?: number | null;
  last_focal_length_px?: number | null;
  frame_dimensions?: DimensionsInfo | null;
}

export interface ChoiceOption {
  id: string;
  label: string;
}

export interface DaemonSnapshot {
  status: StatusSnapshot;
  effects: EffectInfo[];
  sources: SourceDeviceInfo[];
  models: ModelInfo[];
}

const TIER_LABELS: Record<Exclude<ModelTier, "custom">, [string, string]> = {
  small: ["Small", "24M"],
  base: ["Base", "97M"],
  large: ["Large", "334M"],
  huge: ["Huge", "872M"],
};

export function modelDisplayLabel(model: ModelInfo): string {
  if (model.tier === "custom") {
    return model.name;
  }
  const [label, params] = TIER_LABELS[model.tier];
  const suffix = model.streaming ? " · Streaming" : "";
  return `${label}${suffix} (${params})`;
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

export function formatFps(fps: number | null | undefined): string | null {
  if (typeof fps !== "number" || !Number.isFinite(fps) || fps <= 0) {
    return null;
  }
  if (fps >= 10) {
    return `${Math.round(fps)} FPS`;
  }
  return `${fps.toFixed(1)} FPS`;
}

export function formatLatency(ms: number | null | undefined): string | null {
  if (typeof ms !== "number" || !Number.isFinite(ms)) {
    return null;
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(1)} s`;
  }
  return `${Math.round(ms)} ms`;
}

export function cleanSourceLabel(description: string, name: string): string {
  const raw = (description || name).trim();
  return raw.replace(/^(?:PipeWire\s+source|Video:)\s+/iu, "");
}

export function formatPreviewCaption(
  status: StatusSnapshot,
  sources: readonly SourceDeviceInfo[],
): string {
  const parts: string[] = [];
  if (status.frame_dimensions) {
    parts.push(
      `${status.frame_dimensions.width}×${status.frame_dimensions.height}`,
    );
  }
  const fps = formatFps(status.current_fps);
  if (fps) {
    parts.push(fps);
  } else {
    const latency = formatLatency(status.last_inference_ms);
    if (latency) {
      parts.push(latency);
    }
  }
  if (status.source_name && status.source_name !== "none") {
    const matched = sources.find((src) => src.name === status.source_name);
    const label = matched
      ? cleanSourceLabel(matched.description, matched.name)
      : cleanSourceLabel(status.source_description, status.source_name);
    parts.push(label);
  }

  return parts.length > 0
    ? parts.join(" · ")
    : "Ready: choose a camera or video";
}
