// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import type { VarlinkConnection } from "../src/channel.js";
import { VarlinkChannel } from "../src/channel.js";
import { Dp2Client } from "../src/client.js";
import { DaemonLink } from "../src/daemonLink.js";
import type { PreviewFrameInfo } from "../src/generated/wire.js";
import type { DaemonEvent } from "../src/state.js";
import { EFFECTS } from "./daemon.js";
import { FakeUnit } from "./fakeUnit.js";
import { FakeConnection, flushMicrotasks } from "./fakes.js";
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

function previewChannel(
  frame: PreviewFrameInfo,
  requests: Record<string, unknown>[],
): VarlinkChannel {
  return new VarlinkChannel(
    "/run/dp2.sock",
    () => {
      const reply = { error: "org.varlink.service.ExpectedMore" };
      let parameters: Record<string, unknown> | null = null;
      return Promise.resolve({
        send: (bytes: Uint8Array) => {
          const call: { method: string; parameters: Record<string, unknown> } =
            JSON.parse(new TextDecoder().decode(bytes).replace(/\0$/u, ""));
          if (call.method.endsWith(".WatchPreview")) {
            parameters = call.parameters;
            requests.push(call.parameters);
          }
          return Promise.resolve();
        },
        receive: () =>
          Promise.resolve(
            JSON.stringify(
              parameters === null ? reply : { parameters: { frame } },
            ),
          ),
        close: () => {},
      });
    },
    1000,
  );
}

it("follows bytes when the daemon returns a frame to a stream request", async () => {
  const requests: Record<string, unknown>[] = [];
  const frame = { width: 1, height: 1, sequence: 1, rgba_base64: "AQID/w==" };
  const channel = previewChannel(frame, requests);
  const events: DaemonEvent[] = [];
  const link = new DaemonLink(
    new Dp2Client(channel),
    new FakeUnit("active"),
    (event) => events.push(event),
    () => {},
    {
      load: () =>
        Promise.resolve(() => {
          throw new Error("the daemon did not return a node");
        }),
      present: () => {},
    },
  );

  link.start();
  link.followPreview(true);
  await flushMicrotasks();
  link.stop();

  expect(requests).toStrictEqual([
    { stage: "output", stream: true },
    { stage: "output", max_width: 288 },
  ]);
  expect(
    events.filter((event) => event.kind === "preview" && event.frame !== null),
  ).toStrictEqual([{ kind: "preview", frame }]);
});

function nativePreviewChannel(preview: VarlinkConnection): VarlinkChannel {
  const daemon = new StartingDaemon(0);
  return new VarlinkChannel(
    "/run/dp2.sock",
    async () => {
      const other = await daemon.connect();
      let connection = other;
      return {
        send: (bytes: Uint8Array) => {
          const call = new TextDecoder().decode(bytes);
          if (call.includes('"uk.org.orangesquash.dp2.WatchPreview"')) {
            connection = preview;
          }
          return connection.send(bytes);
        },
        receive: () => connection.receive(),
        close: () => connection.close(),
      };
    },
    1000,
  );
}

it("closes the native stream before returning from stop", async () => {
  const calls: string[] = [];
  const preview = new FakeConnection([
    {
      parameters: { stream: { serial: 42, size: { width: 640, height: 480 } } },
      continues: true,
    },
  ]);
  const link = new DaemonLink(
    new Dp2Client(nativePreviewChannel(preview)),
    new FakeUnit("active"),
    () => {},
    () => {},
    {
      load: () =>
        Promise.resolve(() => {
          calls.push("open");
          return () => calls.push("close");
        }),
      present: () => calls.push("present"),
    },
  );

  link.start();
  await flushMicrotasks();
  link.followPreview(true);
  await flushMicrotasks();
  expect(calls.filter((call) => call === "open")).toStrictEqual(["open"]);
  calls.length = 0;
  link.stop();

  expect(calls).toStrictEqual(["present", "close"]);
});

it("closes the native preview without opening a byte watch at EOF", async () => {
  const calls: string[] = [];
  const replies = [
    JSON.stringify({
      parameters: { stream: { serial: 42, size: { width: 640, height: 480 } } },
      continues: true,
    }),
  ];
  const preview: VarlinkConnection = {
    send: () => {
      calls.push("request");
      return Promise.resolve();
    },
    receive: () => Promise.resolve(replies.shift() ?? null),
    close: () => calls.push("socket closed"),
  };
  const link = new DaemonLink(
    new Dp2Client(nativePreviewChannel(preview)),
    new FakeUnit("active"),
    () => {},
    () => {},
    {
      load: () =>
        Promise.resolve(() => {
          calls.push("open");
          return () => calls.push("close");
        }),
      present: () => calls.push("present"),
    },
  );

  link.start();
  link.followPreview(true);
  await flushMicrotasks();
  link.stop();

  expect(calls).toStrictEqual([
    "request",
    "open",
    "socket closed",
    "present",
    "close",
  ]);
});
