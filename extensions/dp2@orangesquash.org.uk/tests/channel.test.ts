// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import { afterEach, expect, it } from "vitest";

import { VarlinkChannel } from "../src/channel.js";
import { ExchangeCancelledError } from "../src/exchangeCancelled.js";
import { FakeConnection, flushMicrotasks, type WireReply } from "./fakes.js";
import { activeTimers, fireTimers } from "./stubs/glib.js";

function channelWith(replies: WireReply[]): {
  channel: VarlinkChannel;
  connection: FakeConnection;
} {
  const connection = new FakeConnection(replies);
  const channel = new VarlinkChannel(
    "/run/dp2.sock",
    () => Promise.resolve(connection),
    5000,
  );
  return { channel, connection };
}

afterEach(() => {
  while (activeTimers() > 0) {
    fireTimers();
  }
});

it("sends one call, returns its reply and closes the connection", async () => {
  const { channel, connection } = channelWith([{ parameters: { ok: true } }]);

  const reply = await channel.call("Shutdown");

  expect([reply, connection.sent, connection.closed]).toStrictEqual([
    { ok: true },
    [{ method: "uk.org.orangesquash.dp2.Shutdown", parameters: {} }],
    true,
  ]);
});

it("reads replies until one does not continue", async () => {
  const { channel, connection } = channelWith([
    { parameters: { step: 1 }, continues: true },
    { parameters: { step: 2 }, continues: true },
    { parameters: { step: 3 } },
    { parameters: { step: 4 } },
  ]);
  const seen: unknown[] = [];

  await channel.exchange(
    "SetModel",
    { id: "s" },
    true,
    (reply) => {
      seen.push(reply);
    },
    null,
  );

  expect([seen, connection.sent, connection.closed]).toStrictEqual([
    [{ step: 1 }, { step: 2 }, { step: 3 }],
    [
      {
        method: "uk.org.orangesquash.dp2.SetModel",
        parameters: { id: "s" },
        more: true,
      },
    ],
    true,
  ]);
});

it("returns the last reply when a continuing stream closes between replies", async () => {
  const first = { step: 1 };
  const replies = [JSON.stringify({ parameters: first, continues: true })];
  const seen: unknown[] = [];
  let closed = false;
  const channel = new VarlinkChannel(
    "/run/dp2.sock",
    () =>
      Promise.resolve({
        send: () => Promise.resolve(),
        receive: () => Promise.resolve(replies.shift() ?? null),
        close: () => {
          closed = true;
        },
      }),
    5000,
  );

  const last = await channel.exchange(
    "WatchStatus",
    {},
    true,
    (reply) => seen.push(reply),
    null,
  );

  expect([last, seen, closed]).toStrictEqual([first, [first], true]);
});

it("stops reading replies once the exchange is cancelled", async () => {
  const { channel, connection } = channelWith([
    { parameters: { step: 1 }, continues: true },
    { parameters: { step: 2 }, continues: true },
    { parameters: { step: 3 } },
  ]);
  const cancellable = new Gio.Cancellable();
  const seen: unknown[] = [];

  const error = await channel
    .exchange(
      "WatchModels",
      {},
      true,
      (reply) => {
        seen.push(reply);
        cancellable.cancel();
      },
      cancellable,
    )
    .catch((err: unknown) => err);

  expect([
    seen,
    error instanceof ExchangeCancelledError && error.method,
    connection.closed,
  ]).toStrictEqual([[{ step: 1 }], "WatchModels", true]);
});

it("rejects with the Varlink error of an error reply", async () => {
  const { channel } = channelWith([
    {
      error: "uk.org.orangesquash.dp2.NoSuchJob",
      parameters: { id: 9 },
    },
  ]);

  await expect(channel.call("GetJob", { id: 9 })).rejects.toThrow(
    "uk.org.orangesquash.dp2.NoSuchJob: id=9",
  );
});

it("gives up on a daemon that never sends the first reply", async () => {
  const { channel, connection } = channelWith([]);

  const call = channel.call("GetStatus");
  await flushMicrotasks();
  fireTimers();

  await expect(call).rejects.toThrow(
    "dp2 did not reply to GetStatus within 5 s",
  );
  expect(connection.closed).toBe(true);
});

it("has no deadline after the first reply of a stream", async () => {
  const { channel, connection } = channelWith([
    { parameters: { step: 1 }, continues: true },
  ]);
  const seen: unknown[] = [];

  const stream = channel.exchange(
    "SetModel",
    {},
    true,
    (reply) => {
      seen.push(reply);
    },
    null,
  );
  await flushMicrotasks();
  const timersWhileWaiting = activeTimers();
  connection.close();

  await expect(stream).rejects.toThrow("connection closed");
  expect([seen, timersWhileWaiting]).toStrictEqual([[{ step: 1 }], 0]);
});
