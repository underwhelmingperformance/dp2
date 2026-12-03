// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { JobLedger } from "../src/jobLedger.js";
import {
  indicatorView,
  menuBody,
  previewPlaceholder,
  toggleView,
} from "../src/views.js";
import { catalogue, daemon, EFFECTS, job, models, status } from "./daemon.js";

it.each([
  [
    "the daemon has not reported",
    {},
    { checked: false, subtitle: { kind: "off" } },
  ],
  [
    "the daemon is starting",
    { presence: "starting" as const },
    { checked: false, subtitle: { kind: "starting" } },
  ],
  [
    "the camera is stopped",
    { status: status({ state: "stopped" }) },
    { checked: false, subtitle: { kind: "off" } },
  ],
  [
    "no input is selected",
    { status: status({ state: "waiting_for_source" }) },
    { checked: true, subtitle: { kind: "choose_input" } },
  ],
  [
    "no cameras are visible and the user has no active seat",
    {
      status: status({
        state: "waiting_for_source",
        camera_discovery_issue: "no_active_seat",
      }),
    },
    { checked: true, subtitle: { kind: "no_active_seat" } },
  ],
  [
    "the effect waits for a model and none is loading",
    {
      status: status({ state: "waiting_for_model" }),
      models: models(catalogue()),
    },
    { checked: true, subtitle: { kind: "waiting_for_model" } },
  ],
  [
    "the effect waits for a model that is loading",
    {
      status: status({ state: "waiting_for_model" }),
      models: models(catalogue(), [
        job({ id: 1, kind: "select_model", model: "s" }),
      ]),
    },
    { checked: true, subtitle: { kind: "loading_model" } },
  ],
  [
    "the first model is cached and preparing",
    {
      status: status({ state: "waiting_for_model" }),
      models: models(catalogue(["s-stream4"]), [
        job({
          id: 1,
          kind: "download_model",
          model: "s-stream4",
          stage: "preparing",
        }),
      ]),
    },
    { checked: true, subtitle: { kind: "loading_model" } },
  ],
  [
    "the effect waits for the model's process to start again",
    {
      status: status({ state: "waiting_for_model" }),
      models: models(catalogue(), [
        job({ id: 2, kind: "restart_model", model: "s" }),
      ]),
    },
    { checked: true, subtitle: { kind: "loading_model" } },
  ],
  [
    "an effect that needs depth runs while the model's process starts again",
    {
      status: status({ active_effect: { id: "background-blur" } }),
      effects: EFFECTS,
      models: models(catalogue(), [
        job({ id: 3, kind: "restart_model", model: "s" }),
      ]),
    },
    { checked: true, subtitle: { kind: "loading_model" } },
  ],
  [
    "an effect that needs no depth runs while the model's process starts again",
    {
      status: status(),
      effects: EFFECTS,
      models: models(catalogue(), [
        job({ id: 4, kind: "restart_model", model: "s" }),
      ]),
    },
    { checked: true, subtitle: { kind: "no_effect" } },
  ],
  [
    "an effect runs while another model is being selected",
    {
      status: status({ active_effect: { id: "background-blur" } }),
      effects: EFFECTS,
      models: models(catalogue(), [
        job({ id: 5, kind: "select_model", model: "b" }),
      ]),
    },
    { checked: true, subtitle: { kind: "effect", name: "background-blur" } },
  ],
  [
    "an effect runs",
    {
      status: status({ active_effect: { id: "background-blur" } }),
      effects: EFFECTS,
    },
    { checked: true, subtitle: { kind: "effect", name: "background-blur" } },
  ],
  [
    "the camera is on standby with an effect",
    {
      status: status({
        state: "standby",
        active_effect: { id: "background-blur" },
      }),
      effects: EFFECTS,
    },
    { checked: true, subtitle: { kind: "effect", name: "background-blur" } },
  ],
  [
    "No Effect runs",
    { status: status() },
    { checked: true, subtitle: { kind: "no_effect" } },
  ],
])("shows the camera's state when %s", (_, parts, expected) => {
  expect(toggleView(daemon(parts))).toStrictEqual(expected);
});

it.each([
  ["streaming", true],
  ["waiting_for_model", true],
  ["standby", false],
  ["waiting_for_source", false],
  ["stopped", false],
])("shows the indicator while the camera publishes video: %s", (state, on) => {
  expect(
    indicatorView(daemon({ status: status({ state }) }), new JobLedger()),
  ).toStrictEqual({
    visible: on,
    streaming: on,
    download: null,
    failed: false,
  });
});

it.each([
  ["streaming", "waiting_for_video"],
  ["waiting_for_model", "waiting_for_video"],
  ["standby", "waiting_for_video"],
  ["waiting_for_source", "camera_off"],
  ["stopped", "camera_off"],
])("describes a preview without a frame: %s", (state, expected) => {
  expect(previewPlaceholder(daemon({ status: status({ state }) }))).toBe(
    expected,
  );
});

it("offers the guided setup while no model is downloaded", () => {
  const state = daemon({
    models: models(catalogue()),
    effects: EFFECTS,
    status: status(),
  });

  expect(menuBody(state, new JobLedger())).toStrictEqual({
    kind: "setup",
    download: { kind: "ready", model: "s-stream4" },
  });
});

it("shows the guided setup's download while it runs", () => {
  const ledger = new JobLedger();
  const update = models(catalogue(), [
    job({ id: 3, model: "s-stream4", received_bytes: 25, total_bytes: 100 }),
  ]);
  ledger.update(update);

  expect(menuBody(daemon({ models: update }), ledger)).toStrictEqual({
    kind: "setup",
    download: { kind: "downloading", fraction: 0.25 },
  });
});

it("lists the effects in their groups once a model is downloaded", () => {
  const state = daemon({
    models: models(catalogue(["s"])),
    effects: EFFECTS,
    status: status({ active_model: "s" }),
  });

  expect(menuBody(state, new JobLedger())).toStrictEqual({
    kind: "effects",
    groups: [
      { group: "background", effects: [EFFECTS[0]] },
      { group: "depth_view", effects: [EFFECTS[1]] },
      { group: null, effects: [EFFECTS[2]] },
    ],
    active: "passthrough",
    depthAvailable: true,
  });
});
