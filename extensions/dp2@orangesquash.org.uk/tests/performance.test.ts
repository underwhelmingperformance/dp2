// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { performanceWarning } from "../src/views.js";
import {
  catalogue,
  daemon,
  EFFECTS,
  models,
  source,
  status,
} from "./daemon.js";

/** A camera that streams Background Blur from a 30 fps input. */
function streaming(fields: Record<string, unknown>) {
  return status({
    active_effect: { id: "background-blur" },
    input_fps: 30,
    ...fields,
  });
}

it.each([
  ["a GPU keeps up", "gpu", 25, null],
  ["a GPU falls behind", "gpu", 17, "cannot_keep_up"],
  ["the CPU keeps up", "cpu", 29, "on_cpu"],
])("appears only when %s is not the case", (_, device, fps, problem) => {
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(["s-stream4"])),
    status: streaming({
      current_fps: fps,
      active_model: "s-stream4",
      accelerator: {
        provider: device === "cpu" ? "cpu" : "migraphx",
        device,
      },
    }),
  });

  expect(performanceWarning(state)?.problem ?? null).toBe(problem);
});

it("never suggests Small while Small is active", () => {
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(["s-stream4"])),
    sources: [source("cam0", true)],
    status: streaming({
      current_fps: 10,
      active_model: "s-stream4",
      accelerator: { provider: "migraphx", device: "gpu" },
    }),
  });

  expect(performanceWarning(state)).toStrictEqual({
    problem: "cannot_keep_up",
    provider: "migraphx",
    processingFps: 10,
    inputFps: 30,
    sourceIsVideo: true,
    hint: "steady_depth",
    actions: [{ kind: "turn_off_steady_depth" }],
  });
});

it.each([
  ["Small is downloaded", ["s", "b"], { kind: "use_small", model: "s" }],
  ["Small is not downloaded", ["b"], { kind: "get_small" }],
])("offers Small while Base is active and %s", (_, local, action) => {
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(local)),
    status: streaming({
      current_fps: 10,
      active_model: "b",
      accelerator: { provider: "migraphx", device: "gpu" },
    }),
  });

  expect(performanceWarning(state)?.actions).toStrictEqual([action]);
});
