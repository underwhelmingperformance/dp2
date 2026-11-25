// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { parameterValue, withParameter } from "../src/effectParameters.js";
import type { EffectParameter, EffectSettings } from "../src/types.js";

const choice = (key: string, defaultValue: string): EffectParameter => ({
  key,
  label: key,
  default: defaultValue,
  kind: "choice",
  choices: [],
});

const toggle = (key: string): EffectParameter => ({
  key,
  label: key,
  default: "false",
  kind: "toggle",
  choices: [],
});

describe("parameterValue", () => {
  it.each<[string, EffectSettings, EffectParameter, string]>([
    [
      "a set custom parameter",
      { id: "depth-fog", parameters: { tint: "golden" } },
      choice("tint", "mist"),
      "golden",
    ],
    [
      "an unset custom parameter",
      { id: "depth-fog", parameters: {} },
      choice("tint", "mist"),
      "mist",
    ],
    [
      "the depth map's colour map",
      { id: "depth-map", depth_map: { colormap: "magma", invert: false } },
      choice("colormap", "turbo"),
      "magma",
    ],
    [
      "the depth map's inversion",
      { id: "depth-map", depth_map: { colormap: "turbo", invert: true } },
      toggle("invert"),
      "true",
    ],
    [
      "the depth map's colour map without depth map settings",
      { id: "depth-map" },
      choice("colormap", "turbo"),
      "turbo",
    ],
  ])("reads %s", (_case, settings, parameter, expected) => {
    expect(parameterValue(settings, parameter)).toBe(expected);
  });
});

describe("withParameter", () => {
  it.each<[string, EffectSettings, EffectParameter, string, EffectSettings]>([
    [
      "a custom parameter",
      { id: "depth-fog", parameters: { density: "heavy" } },
      choice("tint", "mist"),
      "golden",
      { id: "depth-fog", parameters: { density: "heavy", tint: "golden" } },
    ],
    [
      "the depth map's colour map",
      {
        id: "depth-map",
        depth_map: {
          colormap: "turbo",
          range: { min_meters: 1, max_meters: 4 },
          invert: true,
        },
      },
      choice("colormap", "turbo"),
      "viridis",
      {
        id: "depth-map",
        depth_map: {
          colormap: "viridis",
          range: { min_meters: 1, max_meters: 4 },
          invert: true,
        },
      },
    ],
    [
      "the depth map's inversion without depth map settings",
      { id: "depth-map" },
      toggle("invert"),
      "true",
      {
        id: "depth-map",
        depth_map: { colormap: "turbo", range: null, invert: true },
      },
    ],
  ])("sets %s", (_case, settings, parameter, value, expected) => {
    expect(withParameter(settings, parameter, value)).toStrictEqual(expected);
  });
});
