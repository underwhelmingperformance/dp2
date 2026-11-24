// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import type { ModelJob } from "../src/types.js";
import { Dp2VarlinkClient } from "../src/varlink.js";
import { FakeConnection, type WireReply } from "./fakes.js";

function job(overrides: Partial<ModelJob> = {}): ModelJob {
  return {
    id: 4,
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

function clientWith(replies: WireReply[]): {
  client: Dp2VarlinkClient;
  connection: FakeConnection;
} {
  const connection = new FakeConnection(replies);
  const client = new Dp2VarlinkClient("/run/dp2.sock", () =>
    Promise.resolve(connection),
  );
  return { client, connection };
}

it("follows an existing job until it finishes", async () => {
  const running = job({ received_bytes: 5, total_bytes: 10 });
  const done = job({ state: "finished", result: "done" });
  const { client, connection } = clientWith([
    { parameters: { job: running }, continues: true },
    { parameters: { job: done } },
  ]);
  const updates: ModelJob[] = [];

  const finished = await client.models.followJob(4, (update) =>
    updates.push(update),
  );

  expect([finished, updates, connection.sent]).toStrictEqual([
    done,
    [running, done],
    [
      {
        method: "uk.org.orangesquash.dp2.GetJob",
        parameters: { id: 4, notify_job_changes: true },
        more: true,
      },
    ],
  ]);
});

it("rejects when the reply stream ends before the job finishes", async () => {
  const { client } = clientWith([{ parameters: { job: job() } }]);

  await expect(client.models.followSetModel("s", () => {})).rejects.toThrow(
    "SetModel ended before its job finished",
  );
});
