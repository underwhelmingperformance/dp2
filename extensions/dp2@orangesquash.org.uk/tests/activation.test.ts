// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type GLib from "gi://GLib";
import { expect, it } from "vitest";

import { VarlinkChannel } from "../src/channel.js";
import { Dp2Client } from "../src/client.js";
import { DaemonLink } from "../src/daemonLink.js";
import type { DaemonEvent } from "../src/state.js";
import { FakeUnit } from "./fakeUnit.js";
import { flushMicrotasks, sentText } from "./fakes.js";

/** A channel that records the method of each call and never replies. */
function silentChannel(methods: string[]): VarlinkChannel {
  return new VarlinkChannel(
    "/run/dp2.sock",
    () =>
      Promise.resolve({
        send: (bytes: GLib.Bytes) => {
          const call: { method: string } = JSON.parse(
            sentText(bytes).replace(/\0$/u, ""),
          );
          methods.push(call.method.replace("uk.org.orangesquash.dp2.", ""));
          return Promise.resolve();
        },
        receive: () => new Promise<string>(() => {}),
        close: () => {},
      }),
    1000,
  );
}

it("asks a stopped daemon to start once, through its socket", async () => {
  const methods: string[] = [];
  const unit = new FakeUnit("inactive");
  const events: DaemonEvent[] = [];
  const link = new DaemonLink(
    new Dp2Client(silentChannel(methods)),
    unit,
    (event) => events.push(event),
    () => {},
  );

  link.start();
  await flushMicrotasks();
  const asked = [...methods];
  unit.set("activating");
  unit.set("active");
  unit.set("inactive");
  await flushMicrotasks();
  link.stop();

  expect({
    asked,
    later: methods.filter((method) => method === "GetStatus"),
    presence: events
      .map((event) => event.kind)
      .filter((kind) => ["started", "starting", "stopped"].includes(kind)),
  }).toStrictEqual({
    asked: ["GetStatus"],
    later: ["GetStatus"],
    presence: ["stopped", "starting", "started", "stopped"],
  });
});

it("does not ask a running daemon to start", async () => {
  const methods: string[] = [];
  const link = new DaemonLink(
    new Dp2Client(silentChannel(methods)),
    new FakeUnit("active"),
    () => {},
    () => {},
  );

  link.start();
  await flushMicrotasks();
  link.stop();

  expect(methods.includes("GetStatus")).toBe(false);
});
