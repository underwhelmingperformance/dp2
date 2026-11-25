// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { modelMenuState } from "../src/modelState.js";
import type { ModelInfo, ModelJob } from "../src/types.js";
import { catalog, job as anyJob, model as localModel } from "./fixtures.js";

/** A Small model that is not downloaded, with `overrides`. */
function model(overrides: Partial<ModelInfo> = {}): ModelInfo {
  return localModel({ state: "remote", ...overrides });
}

function job(overrides: Partial<ModelJob> = {}): ModelJob {
  return anyJob({ id: 4, ...overrides });
}

it("lists models with their status, the active model and job cancellation", () => {
  const state = modelMenuState(
    catalog([
      model({ state: "local", removable: true }),
      model({ id: "b", tier: "base", size_label: "97M", job_id: 4 }),
    ]),
    [
      job({ model: "b", received_bytes: 25, total_bytes: 100 }),
      job({ id: 5, kind: "refresh_models", model: null, state: "waiting" }),
    ],
    "s",
  );

  expect(state).toStrictEqual({
    title: "Model: Small (24M)",
    activeIconName: "dp2-model-s-symbolic",
    rows: [
      {
        id: "s",
        label: "Small (24M)",
        iconName: "dp2-model-s-symbolic",
        active: true,
        sensitive: true,
      },
      {
        id: "b",
        label: "Base (97M) · 25%",
        iconName: "dp2-model-b-symbolic",
        active: false,
        sensitive: true,
      },
    ],
    cancels: [
      { jobId: 4, label: "Cancel Base (97M)" },
      { jobId: 5, label: "Cancel Refresh" },
    ],
    removals: [{ id: "s", label: "Remove Small (24M) Download" }],
    refreshSensitive: true,
    notice: null,
  });
});

it("disables what needs a download when downloads are disabled", () => {
  const state = modelMenuState(
    catalog(
      [
        model({ state: "local" }),
        model({ id: "b", tier: "base", size_label: "97M" }),
      ],
      false,
    ),
    [],
    null,
  );

  expect(state).toStrictEqual({
    title: "Model",
    activeIconName: null,
    rows: [
      {
        id: "s",
        label: "Small (24M)",
        iconName: "dp2-model-s-symbolic",
        active: false,
        sensitive: true,
      },
      {
        id: "b",
        label: "Base (97M) · Not Downloaded",
        iconName: "dp2-model-b-symbolic",
        active: false,
        sensitive: false,
      },
    ],
    cancels: [],
    removals: [],
    refreshSensitive: false,
    notice: "Downloads are disabled (--no-auto-download)",
  });
});
