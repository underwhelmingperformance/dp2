// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type { SourceDeviceInfo, StatusSnapshot } from "./types.js";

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
  if (status.state === "stopped") {
    return "Camera stopped";
  }
  if (status.frame_error) {
    return `Frames dropped: ${status.frame_error}`;
  }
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
