// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import { expect, it } from "vitest";

import { DaemonLink, type DaemonLinkClient } from "../src/daemonLink.js";
import type {
  EffectInfo,
  SourceDeviceInfo,
  StatusSnapshot,
} from "../src/types.js";
import { FakeUnit } from "./fakeUnit.js";
import { flushMicrotasks } from "./fakes.js";
import { status } from "./fixtures.js";

/** A daemon whose streams stay open until they are cancelled. */
class FakeDaemon implements DaemonLinkClient {
  readonly calls: string[] = [];
  private statusListener: ((status: StatusSnapshot) => void) | null = null;

  watchStatus(onUpdate: (status: StatusSnapshot) => void): Promise<void> {
    this.calls.push("WatchStatus");
    this.statusListener = onUpdate;
    return new Promise(() => {});
  }

  watchSources(onUpdate: (sources: SourceDeviceInfo[]) => void): Promise<void> {
    this.calls.push("WatchSources");
    onUpdate([
      { name: "cam0", description: "Camera", is_imported_video: false },
    ]);
    return new Promise(() => {});
  }

  listEffects(): Promise<EffectInfo[]> {
    this.calls.push("ListEffects");
    return Promise.resolve([]);
  }

  sendStatus(snapshot: StatusSnapshot): void {
    this.statusListener?.(snapshot);
  }
}

it("follows the daemon only while its unit runs, and lists the effects on each start", async () => {
  const unit = new FakeUnit();
  const daemon = new FakeDaemon();
  const events: string[] = [];
  const link = new DaemonLink(
    daemon,
    unit,
    [],
    {
      status: (snapshot) => events.push(`status ${snapshot.state}`),
      sources: (sources) => events.push(`sources ${sources.length}`),
      effects: (effects) => events.push(`effects ${effects.length}`),
      started: () => events.push("started"),
      stopped: () => events.push("stopped"),
      failed: (action) => events.push(`failed ${action}`),
    },
    new Gio.Cancellable(),
  );

  link.start();
  const whileStopped = [...daemon.calls];
  unit.set("active");
  await flushMicrotasks();
  daemon.sendStatus(status({ state: "waiting_for_source" }));
  unit.set("inactive");
  link.stop();

  expect({ whileStopped, calls: daemon.calls, events }).toStrictEqual({
    whileStopped: [],
    calls: ["WatchStatus", "WatchSources", "ListEffects"],
    events: [
      "stopped",
      "sources 1",
      "started",
      "effects 0",
      "status waiting_for_source",
      "stopped",
    ],
  });
});
