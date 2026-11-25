// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import {
  cleanSourceLabel,
  formatFps,
  formatLatency,
  formatPreviewCaption,
} from "../src/format.js";
import type { StatusSnapshot } from "../src/types.js";
import { status } from "./fixtures.js";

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

const captionCases: [string, StatusSnapshot, string][] = [
  ["an idle daemon", status({}), "Ready: choose a camera or video"],
  ["an exiting daemon", status({ state: "exited" }), "Depth camera exiting"],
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
  [
    "a camera that was unplugged",
    status({
      state: "waiting_for_source",
      source_name: "cam0",
      source_error: "video source error: camera unplugged",
    }),
    "Source failed: video source error: camera unplugged",
  ],
];

describe("formatPreviewCaption", () => {
  it.each(captionCases)("captions %s", (_case, snapshot, expected) => {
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
