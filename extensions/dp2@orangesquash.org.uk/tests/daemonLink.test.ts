// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import type { VarlinkConnection } from "../src/channel.js";
import { VarlinkChannel } from "../src/channel.js";
import { Dp2Client } from "../src/client.js";
import { DaemonLink } from "../src/daemonLink.js";
import type { DaemonEvent } from "../src/state.js";
import { EFFECTS } from "./daemon.js";
import { FakeUnit } from "./fakeUnit.js";
import { flushMicrotasks } from "./fakes.js";
import { fireTimers } from "./stubs/glib.js";

/**
 * A daemon that is still starting: it refuses every call, except that it
 * lists the effects once `listEffectsAfter` calls to `ListEffects` have
 * failed.
 */
class StartingDaemon {
  private listEffectsFailures: number;

  constructor(listEffectsAfter: number) {
    this.listEffectsFailures = listEffectsAfter;
  }

  connect(): Promise<VarlinkConnection> {
    let method = "";
    return Promise.resolve({
      send: (bytes: Uint8Array) => {
        const text = new TextDecoder().decode(bytes).replace(/\0$/u, "");
        const call: unknown = JSON.parse(text);
        method =
          typeof call === "object" &&
          call !== null &&
          "method" in call &&
          typeof call.method === "string"
            ? call.method
            : "";
        return Promise.resolve();
      },
      receive: () => Promise.resolve(JSON.stringify(this.reply(method))),
      close: () => {},
    });
  }

  private reply(method: string): object {
    if (
      method === "uk.org.orangesquash.dp2.ListEffects" &&
      this.listEffectsFailures === 0
    ) {
      return { parameters: { effects: EFFECTS } };
    }
    if (method === "uk.org.orangesquash.dp2.ListEffects") {
      this.listEffectsFailures -= 1;
    }
    return { error: "org.varlink.service.ExpectedMore" };
  }
}

it("lists the effects again when the first attempt fails", async () => {
  const daemon = new StartingDaemon(1);
  const channel = new VarlinkChannel(
    "/run/dp2.sock",
    () => daemon.connect(),
    1000,
  );
  const events: DaemonEvent[] = [];
  const link = new DaemonLink(
    new Dp2Client(channel),
    new FakeUnit("active"),
    (event) => events.push(event),
    () => {},
  );

  link.start();
  await flushMicrotasks();
  fireTimers();
  await flushMicrotasks();
  link.stop();

  expect(events.filter((event) => event.kind === "effects")).toStrictEqual([
    { kind: "effects", effects: EFFECTS },
  ]);
});
