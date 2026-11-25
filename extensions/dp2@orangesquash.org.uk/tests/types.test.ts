// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import {
  describeFinishedJob,
  effectWaitNote,
  modelDisplayLabel,
  modelIconName,
  modelStatusSuffix,
  type ModelInfo,
  type ModelJob,
  type StatusSnapshot,
} from "../src/types.js";
import {
  cleanSourceLabel,
  formatFps,
  formatLatency,
  formatPreviewCaption,
} from "../src/format.js";

function model(overrides: Partial<ModelInfo> = {}): ModelInfo {
  return {
    id: "s",
    name: "Depth Pro 2 S",
    description: "Fast model",
    size_label: "24M",
    tier: "small",
    streaming: false,
    state: "local",
    job_id: null,
    removable: false,
    ...overrides,
  };
}

function job(overrides: Partial<ModelJob> = {}): ModelJob {
  return {
    id: 7,
    kind: "select_model",
    model: "s",
    state: "running",
    result: null,
    received_bytes: null,
    total_bytes: null,
    message: null,
    refresh_results: [],
    ...overrides,
  };
}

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
      model({ state: "remote", last_error: "checksum mismatch" }),
      [],
      " · Download Failed",
    ],
    [
      "a local model whose last job failed",
      model({ last_error: "corrupt ONNX graph" }),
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

function status(overrides: Partial<StatusSnapshot>): StatusSnapshot {
  return {
    running: true,
    state: "streaming",
    frames_dropped: 0,
    source_name: "none",
    source_description: "No video source selected",
    sink_name: "dp2-depth",
    sink_description: "Depth Pro 2 Camera",
    active_effect: { id: "depth-map" },
    frames_processed: 0,
    ...overrides,
  };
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

describe("formatting", () => {
  it.each([
    [null, null],
    [0, null],
    [Number.NaN, null],
    [7.25, "7.3 FPS"],
    [59.6, "60 FPS"],
  ])("formats %s FPS as %s", (fps, expected) => {
    expect(formatFps(fps)).toBe(expected);
  });

  it.each([
    [undefined, null],
    [42.4, "42 ms"],
    [1250, "1.3 s"],
  ])("formats %s ms latency as %s", (ms, expected) => {
    expect(formatLatency(ms)).toBe(expected);
  });

  it.each([
    ["PipeWire source Front Camera", "cam0", "Front Camera"],
    ["Video: flower.webm", "dp2-video-flower", "flower.webm"],
    ["", "cam1", "cam1"],
  ])("cleans %s", (description, name, expected) => {
    expect(cleanSourceLabel(description, name)).toBe(expected);
  });
});

describe("formatPreviewCaption", () => {
  it.each([
    ["an idle daemon", status({}), "Ready: choose a camera or video"],
    [
      "a running camera",
      status({
        source_name: "cam0",
        source_description: "PipeWire source cam0",
        frame_dimensions: { width: 640, height: 480 },
        current_fps: 29.7,
      }),
      "640×480 · 30 FPS · Front Camera",
    ],
    [
      "a source still loading its model",
      status({
        source_name: "cam0",
        current_fps: null,
        last_inference_ms: 380,
      }),
      "380 ms · Front Camera",
    ],
    [
      "a camera whose frames fail",
      status({
        source_name: "cam0",
        frame_dimensions: { width: 640, height: 480 },
        frame_error: "depth estimation failed: GPU reset",
      }),
      "Frames dropped: depth estimation failed: GPU reset",
    ],
  ])("captions %s", (_case, snapshot, expected) => {
    const sources = [
      {
        name: "cam0",
        description: "PipeWire source Front Camera",
        is_imported_video: false,
      },
    ];
    expect(formatPreviewCaption(snapshot, sources)).toBe(expected);
  });
});

describe("effectWaitNote", () => {
  const depthMap = { id: "depth-map", colormap: "turbo" };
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
