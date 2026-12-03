// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { performanceWarning } from "../src/performance.js";
import {
  catalogue,
  daemon,
  EFFECTS,
  job,
  models,
  source,
  status,
} from "./daemon.js";

/**
 * A camera that streams Background Blur from a 30 fps input whose frames
 * arrive at 30 fps.
 */
function streaming(fields: Record<string, unknown>) {
  return status({
    active_effect: { id: "background-blur" },
    input_fps: 30,
    current_fps: 30,
    ...fields,
  });
}

it.each([
  ["stays hidden while a GPU keeps up", "gpu", 25, null],
  ["appears when a GPU falls behind", "gpu", 17, "cannot_keep_up"],
  ["stays hidden while the CPU keeps up", "cpu", 29, null],
  ["appears when the CPU falls behind", "cpu", 17, "on_cpu"],
])("%s", (_, device, fps, problem) => {
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(["s-stream4"])),
    status: streaming({
      depth_fps: fps,
      active_model: "s-stream4",
      accelerator: {
        provider: device === "cpu" ? "cpu" : "migraphx",
        device,
      },
    }),
  });

  expect(performanceWarning(state)?.problem ?? null).toBe(problem);
});

it("stays hidden while the model loads again", () => {
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(["s-stream4"]), [
      job({ id: 1, kind: "restart_model", model: "s-stream4" }),
    ]),
    status: streaming({
      depth_fps: 2,
      active_model: "s-stream4",
      accelerator: { provider: "migraphx", device: "gpu" },
    }),
  });

  expect(performanceWarning(state)).toBeNull();
});

it("stays hidden while a slowed camera's frames keep depth busy", () => {
  // A camera with its privacy shutter closed sends a placeholder at about
  // a third of its negotiated rate.
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(["s-stream4"])),
    status: streaming({
      current_fps: 9.6,
      depth_fps: 9.6,
      active_model: "s-stream4",
      accelerator: { provider: "migraphx", device: "gpu" },
    }),
  });

  expect(performanceWarning(state)).toBeNull();
});

it("never suggests Small while Small is active", () => {
  const state = daemon({
    effects: EFFECTS,
    models: models(catalogue(["s-stream4"])),
    sources: [source("cam0", true)],
    status: streaming({
      depth_fps: 10,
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
      depth_fps: 10,
      active_model: "b",
      accelerator: { provider: "migraphx", device: "gpu" },
    }),
  });

  expect(performanceWarning(state)?.actions).toStrictEqual([action]);
});
