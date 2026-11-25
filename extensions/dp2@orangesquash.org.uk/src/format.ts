// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { VarlinkReplyError } from "./protocol.js";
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
  if (status.state === "exited") {
    return "Depth camera exiting";
  }
  if (status.source_error) {
    return `Source failed: ${status.source_error}`;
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
  if (status.source_name) {
    const matched = sources.find((src) => src.name === status.source_name);
    const label = matched
      ? cleanSourceLabel(matched.description, matched.name)
      : cleanSourceLabel(status.source_description ?? "", status.source_name);
    parts.push(label);
  }

  return parts.length > 0
    ? parts.join(" · ")
    : "Ready: choose a camera or video";
}

/** Sentences for the daemon errors that a user can cause from the menu. */
const ERROR_SENTENCES: Readonly<Record<string, string>> = {
  ModelRequired: "This effect needs a depth model. Select a model first.",
  DownloadDisabled:
    "Downloads are disabled, so this model cannot be downloaded.",
  RefreshDisabled: "Downloads are disabled, so models cannot be refreshed.",
  ModelInUse:
    "The model is active or has a job running, so it cannot be removed.",
  NotRemovable: "This model is not a downloaded copy, so it cannot be removed.",
};

/**
 * Returns a sentence describing `err` for a notification: a fixed sentence
 * for an error that the user can cause, the daemon's own message for other
 * daemon errors, and the message of any other error.
 */
export function describeError(err: unknown): string {
  if (err instanceof VarlinkReplyError) {
    const sentence = ERROR_SENTENCES[err.shortName];
    if (sentence) {
      return sentence;
    }
    const message = err.parameters["message"];
    return typeof message === "string" ? message : err.message;
  }
  return err instanceof Error ? err.message : String(err);
}
