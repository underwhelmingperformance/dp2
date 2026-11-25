// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { VarlinkChannel } from "../src/channel.js";
import { Dp2Client } from "../src/client.js";
import { Dp2RequestError } from "../src/dp2Error.js";
import { modelId } from "../src/generated/wire.js";
import { FakeConnection, type WireReply } from "./fakes.js";

function clientWith(replies: WireReply[]): {
  client: Dp2Client;
  connection: FakeConnection;
} {
  const connection = new FakeConnection(replies);
  const channel = new VarlinkChannel(
    "/run/dp2.sock",
    () => Promise.resolve(connection),
    1000,
  );
  return { client: new Dp2Client(channel), connection };
}

describe("Dp2Client", () => {
  it("sends the typed parameters and decodes the reply", async () => {
    const { client, connection } = clientWith([
      { parameters: { models: [], downloads: "off" } },
    ]);

    const reply = await client.call(
      "ListModels",
      { id: modelId.decode("s", "test") },
      null,
    );

    expect({ reply, sent: connection.sent }).toStrictEqual({
      reply: { models: [], downloads: "off" },
      sent: [
        {
          method: "uk.org.orangesquash.dp2.ListModels",
          parameters: { id: "s" },
        },
      ],
    });
  });

  it("rejects an error reply with the decoded error", async () => {
    const { client } = clientWith([
      {
        error: "uk.org.orangesquash.dp2.DownloadDisabled",
        parameters: { id: "b" },
      },
    ]);

    const error = await client
      .call("DownloadModel", { id: modelId.decode("b", "test") }, null)
      .catch((err: unknown) => err);

    expect(error).toBeInstanceOf(Dp2RequestError);
    expect(
      error instanceof Dp2RequestError && {
        method: error.method,
        reason: error.reason,
      },
    ).toStrictEqual({
      method: "DownloadModel",
      reason: { name: "DownloadDisabled", parameters: { id: "b" } },
    });
  });
});
