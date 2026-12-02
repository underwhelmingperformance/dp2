// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import {
  DaemonPresenceMonitor,
  type DaemonPresence,
  presenceOf,
} from "../src/presence.js";
import { FakeUnit } from "./fakeUnit.js";

describe("presenceOf", () => {
  it.each<[string, DaemonPresence]>([
    ["active", "running"],
    ["reloading", "running"],
    ["activating", "starting"],
    ["deactivating", "stopped"],
    ["inactive", "stopped"],
    ["failed", "stopped"],
  ])("treats %s as %s", (activeState, expected) => {
    expect(presenceOf(activeState)).toBe(expected);
  });
});

describe("DaemonPresenceMonitor", () => {
  it("reports each change of presence once, starting with the current one", () => {
    const unit = new FakeUnit("inactive");
    const calls: DaemonPresence[] = [];
    const monitor = new DaemonPresenceMonitor(unit, {
      running: () => calls.push("running"),
      starting: () => calls.push("starting"),
      stopped: () => calls.push("stopped"),
    });

    monitor.start();
    unit.set("activating");
    unit.set("active");
    unit.set("reloading");
    unit.set("deactivating");
    unit.set("inactive");
    monitor.stop();
    unit.set("active");

    expect({
      calls,
      unfollowed: unit.unfollowed,
      current: monitor.current,
    }).toStrictEqual({
      calls: ["stopped", "starting", "running", "stopped"],
      unfollowed: 1,
      current: null,
    });
  });
});
