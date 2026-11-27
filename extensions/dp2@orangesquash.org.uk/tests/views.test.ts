// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { JobLedger } from "../src/jobLedger.js";
import { menuBody, toggleView } from "../src/views.js";
import { catalogue, daemon, EFFECTS, job, models, status } from "./daemon.js";

it.each([
  [
    "the daemon has not reported",
    {},
    { checked: false, subtitle: { kind: "off" } },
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
    "an effect runs",
    {
      status: status({ active_effect: { id: "background-blur" } }),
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
