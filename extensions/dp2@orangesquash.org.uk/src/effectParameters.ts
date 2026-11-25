// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type {
  DepthMapSettings,
  EffectParameter,
  EffectSettings,
} from "./types.js";

/** The depth map's settings when a request leaves them out. */
const DEFAULT_DEPTH_MAP: DepthMapSettings = {
  colormap: "turbo",
  range: null,
  invert: false,
};

/**
 * The depth map takes its colour map and inversion in `depth_map`. Every
 * other parameter goes in `parameters`.
 */
function depthMapField(
  settings: EffectSettings,
  parameter: EffectParameter,
): "colormap" | "invert" | null {
  if (settings.id !== "depth-map") {
    return null;
  }
  if (parameter.key === "colormap" || parameter.key === "invert") {
    return parameter.key;
  }
  return null;
}

/** Returns the value of `parameter` in `settings`, or its default. */
export function parameterValue(
  settings: EffectSettings,
  parameter: EffectParameter,
): string {
  const field = depthMapField(settings, parameter);
  if (field === null) {
    return settings.parameters?.[parameter.key] ?? parameter.default;
  }
  const depthMap = settings.depth_map;
  return depthMap ? String(depthMap[field]) : parameter.default;
}

/** Returns a copy of `settings` with `parameter` set to `value`. */
export function withParameter(
  settings: EffectSettings,
  parameter: EffectParameter,
  value: string,
): EffectSettings {
  const field = depthMapField(settings, parameter);
  if (field === null) {
    return {
      ...settings,
      parameters: { ...settings.parameters, [parameter.key]: value },
    };
  }
  const depthMap = settings.depth_map ?? DEFAULT_DEPTH_MAP;
  return {
    ...settings,
    depth_map:
      field === "invert"
        ? { ...depthMap, invert: value === "true" }
        : { ...depthMap, colormap: value },
  };
}
