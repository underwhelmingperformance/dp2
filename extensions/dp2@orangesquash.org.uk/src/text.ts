// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";

import type { EffectGroup } from "./generated/wire.js";
import type { PerformanceAction, PerformanceWarning } from "./performance.js";
import type {
  PreviewPlaceholder,
  SetupDownload,
  ToggleSubtitle,
} from "./views.js";

/** A request that the user made from the menu. */
export type UserAction =
  | "start_camera"
  | "stop_camera"
  | "change_effect"
  | "download_model"
  | "change_model"
  | "open_settings";

export function placeholderText(placeholder: PreviewPlaceholder): string {
  switch (placeholder) {
    case "waiting_for_video":
      return _("Waiting for video");
    case "camera_off":
      return _("Camera is off");
  }
}

export function subtitleText(subtitle: ToggleSubtitle): string {
  switch (subtitle.kind) {
    case "off":
      return _("Off");
    case "starting":
      return _("Starting…");
    case "choose_input":
      return _("Choose an input");
    case "no_active_seat":
      return _("No active local session");
    case "waiting_for_model":
      return _("Waiting for a model");
    case "loading_model":
      return _("Preparing depth model");
    case "no_effect":
      return _("No effect");
    case "effect":
      return _(subtitle.name);
  }
}

export function groupText(group: EffectGroup | null): string | null {
  switch (group) {
    case "background":
      return _("Background");
    case "scene":
      return _("Scene");
    case "depth_view":
      return _("Depth View");
    case null:
      return null;
  }
}

export function setupButtonText(download: SetupDownload): string {
  switch (download.kind) {
    case "ready":
      return _("Download");
    case "downloading":
      return _("Downloading…");
    case "failed":
      return _("Resume");
    case "downloads_off":
      return _("Model downloads are off");
  }
}

export function warningTitle(warning: PerformanceWarning): string {
  return warning.problem === "on_cpu"
    ? _("Depth Is Running on the CPU")
    : _("Depth Cannot Keep Up");
}

export function warningBody(warning: PerformanceWarning): string {
  const rate = (
    warning.sourceIsVideo
      ? _(
          "Depth estimation processes {processing} of the video’s {input} frames per second.",
        )
      : _(
          "Depth estimation processes {processing} of the camera’s {input} frames per second.",
        )
  )
    .replace("{processing}", warning.processingFps.toFixed(0))
    .replace("{input}", warning.inputFps.toFixed(0));
  return `${rate} ${hintText(warning.hint)}`;
}

function hintText(hint: PerformanceWarning["hint"]): string {
  switch (hint) {
    case "graphics_card":
      return _("A supported graphics card would be much faster.");
    case "smaller_model_or_steady_depth":
      return _("A smaller model or turning off Steady Depth would help.");
    case "smaller_model":
      return _("A smaller model would help.");
    case "steady_depth":
      return _("Turning off Steady Depth would help.");
    case "faster_graphics_card":
      return _("A faster graphics card would help.");
  }
}

export function warningActionText(action: PerformanceAction): string {
  switch (action.kind) {
    case "use_small":
      return _("Use Small");
    case "get_small":
      return _("Get Small");
    case "turn_off_steady_depth":
      return _("Turn Off Steady Depth");
  }
}

/** The title of the notification about a failed request. */
export function failureTitle(action: UserAction): string {
  switch (action) {
    case "start_camera":
      return _("Could Not Turn On Depth Camera");
    case "stop_camera":
      return _("Could Not Turn Off Depth Camera");
    case "change_effect":
      return _("Could Not Change the Effect");
    case "download_model":
      return _("Could Not Download the Model");
    case "change_model":
      return _("Could Not Change the Model");
    case "open_settings":
      return _("Could Not Open Depth Camera Settings");
  }
}
