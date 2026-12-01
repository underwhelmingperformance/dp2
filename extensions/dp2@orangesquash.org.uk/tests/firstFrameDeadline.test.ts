// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { afterEach, describe, expect, it } from "vitest";

import { firstFrameDeadline } from "../src/firstFrameDeadline.js";
import { activeTimers, fireTimers } from "./stubs/glib.js";

describe("firstFrameDeadline", () => {
  afterEach(() => {
    fireTimers();
  });

  it.each([
    { frames: 0, failures: ["the PipeWire stream did not deliver a frame"] },
    { frames: 1, failures: [] },
    { frames: 3, failures: [] },
  ])(
    "reports a failure only when no frame arrives ($frames frames)",
    ({ frames, failures }) => {
      const reported: string[] = [];
      const deadline = firstFrameDeadline((message) => reported.push(message));
      for (let frame = 0; frame < frames; frame += 1) {
        deadline.frameArrived();
      }

      fireTimers();

      expect({ reported, timers: activeTimers() }).toStrictEqual({
        reported: failures,
        timers: 0,
      });
    },
  );

  it("removes its timer when cancelled before the first frame", () => {
    const reported: string[] = [];
    const deadline = firstFrameDeadline((message) => reported.push(message));

    deadline.cancel();

    expect({ reported, timers: activeTimers() }).toStrictEqual({
      reported: [],
      timers: 0,
    });
  });
});
