// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import {
  describeFinishedJob,
  modelDisplayLabel,
  modelIconName,
  modelStatusSuffix,
} from "../src/modelText.js";
import { effectWaitNote, type ModelJob } from "../src/types.js";
import { failedSelection, job, model, status } from "./fixtures.js";

describe("modelDisplayLabel and modelIconName", () => {
  it.each([
    [model(), "Small (24M)", "dp2-model-s-symbolic"],
    [
      model({ tier: "base", streaming: true, size_label: "97M" }),
      "Base · Streaming (97M)",
      "dp2-model-stream-symbolic",
    ],
    [
      model({ tier: "large", size_label: "334M" }),
      "Large (334M)",
      "dp2-model-l-symbolic",
    ],
    [
      model({ tier: "huge", size_label: "872M" }),
      "Huge (872M)",
      "dp2-model-l-symbolic",
    ],
    [
      model({ tier: "custom", name: "My model" }),
      "My model",
      "dp2-model-s-symbolic",
    ],
  ])("labels %o", (info, label, icon) => {
    expect([modelDisplayLabel(info), modelIconName(info)]).toStrictEqual([
      label,
      icon,
    ]);
  });
});

describe("modelStatusSuffix", () => {
  it.each([
    ["a local model", model(), [], ""],
    ["a remote model", model({ state: "remote" }), [], " · Download"],
    [
      "a queued download",
      model({ state: "remote", job_id: 7 }),
      [job({ state: "waiting" })],
      " · Queued",
    ],
    [
      "a running download",
      model({ state: "remote", job_id: 7 }),
      [job({ received_bytes: 457, total_bytes: 1000 })],
      " · 45%",
    ],
    [
      "a model being loaded",
      model({ job_id: 7 }),
      [job({ received_bytes: null, total_bytes: null })],
      " · Loading",
    ],
    [
      "a failed download",
      model({
        state: "remote",
        last_job: failedSelection(2, "checksum mismatch"),
      }),
      [],
      " · Download Failed",
    ],
    [
      "a local model whose last job failed",
      model({ last_job: failedSelection(2, "corrupt ONNX graph") }),
      [],
      " · Failed",
    ],
    [
      "a job for another model",
      model({ state: "remote", job_id: 8 }),
      [job()],
      " · Download",
    ],
  ])("describes %s", (_case, info, jobs, expected) => {
    expect(modelStatusSuffix(info, jobs, true)).toBe(expected);
  });
});

it("marks a remote model as not downloaded when downloads are disabled", () => {
  expect(modelStatusSuffix(model({ state: "remote" }), [], false)).toBe(
    " · Not Downloaded",
  );
});

function finished(overrides: Partial<ModelJob>): ModelJob {
  return job({ state: "finished", result: "done", ...overrides });
}

describe("describeFinishedJob", () => {
  it.each([
    [
      "a failed job",
      finished({ result: "failed", message: "checksum mismatch" }),
      "checksum mismatch",
    ],
    [
      "a failed job without a message",
      finished({ result: "failed" }),
      "The model job failed.",
    ],
    ["a cancelled job", finished({ result: "canceled" }), null],
    ["a successful selection", finished({}), null],
    [
      "a refresh with nothing to do",
      finished({
        kind: "refresh_models",
        refresh_results: [{ id: "s", status: "up_to_date" }],
      }),
      "All cached models are up to date.",
    ],
    [
      "a refresh with mixed outcomes",
      finished({
        kind: "refresh_models",
        refresh_results: [
          { id: "s", status: "updated" },
          { id: "b", status: "fallback_cached", message: "offline" },
          { id: "s-stream4", status: "failed", message: "disk full" },
        ],
      }),
      "1 updated, 1 kept the cached copy, 1 failed\nb: offline\ns-stream4: disk full",
    ],
  ])("describes %s", (_case, finishedJob, expected) => {
    expect(describeFinishedJob(finishedJob)).toBe(expected);
  });
});

describe("effectWaitNote", () => {
  const depthMap = {
    id: "depth-map",
    depth_map: { colormap: "turbo", invert: false },
  };
  it.each([
    ["a streaming camera", { state: "streaming" as const }, [], null],
    [
      "a camera waiting for a model being loaded",
      { state: "waiting_for_model" as const },
      [job({ state: "waiting" })],
      "Waiting for Model",
    ],
    [
      "a camera waiting with no model being loaded",
      { state: "waiting_for_model" as const },
      [],
      "Needs a Model",
    ],
  ])("describes %s", (_case, overrides, jobs, expected) => {
    expect(
      effectWaitNote(status({ active_effect: depthMap, ...overrides }), jobs),
    ).toBe(expected);
  });
});
