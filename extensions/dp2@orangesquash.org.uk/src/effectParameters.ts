// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type { EffectParameter, EffectSettings } from "./types.js";

/**
 * The depth map takes its colour map and inversion as fields of its own
 * settings. Every other parameter goes in `parameters`.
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
  const value = settings[field];
  return value === null || value === undefined
    ? parameter.default
    : String(value);
}

/** Returns a copy of `settings` with `parameter` set to `value`. */
export function withParameter(
  settings: EffectSettings,
  parameter: EffectParameter,
  value: string,
): EffectSettings {
  const field = depthMapField(settings, parameter);
  if (field === "colormap") {
    return { ...settings, colormap: value };
  }
  if (field === "invert") {
    return { ...settings, invert: value === "true" };
  }
  return {
    ...settings,
    parameters: { ...settings.parameters, [parameter.key]: value },
  };
}
