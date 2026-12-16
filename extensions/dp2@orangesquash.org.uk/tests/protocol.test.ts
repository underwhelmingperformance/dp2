// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type GLib from "gi://GLib";
import { describe, expect, it } from "vitest";

import { VarlinkReplyError, decodeReply, encodeCall } from "../src/protocol.js";
import { sentText } from "./fakes.js";

const encoder = new TextEncoder();

function message(bytes: GLib.Bytes): unknown {
  const text = sentText(bytes);
  expect(text.endsWith("\0")).toBe(true);
  return JSON.parse(text.slice(0, -1));
}

describe("encodeCall", () => {
  it.each([
    [
      false,
      {
        method: "uk.org.orangesquash.dp2.SetModel",
        parameters: { id: "b" },
      },
    ],
    [
      true,
      {
        method: "uk.org.orangesquash.dp2.SetModel",
        parameters: { id: "b" },
        more: true,
      },
    ],
  ])("encodes a call with more=%s", (more, expected) => {
    expect(message(encodeCall("SetModel", { id: "b" }, more))).toStrictEqual(
      expected,
    );
  });
});

describe("decodeReply", () => {
  it.each([
    [
      "a final reply",
      '{"parameters":{"job":{"id":1}}}',
      { parameters: { job: { id: 1 } }, continues: false },
    ],
    [
      "a streamed reply",
      '{"parameters":{"job":{"id":1}},"continues":true}',
      { parameters: { job: { id: 1 } }, continues: true },
    ],
    ["a reply without parameters", "{}", { parameters: {}, continues: false }],
  ])("decodes %s", (_case, raw, expected) => {
    expect(decodeReply("SetModel", encoder.encode(raw))).toStrictEqual(
      expected,
    );
  });
});

describe("decodeReply for an error reply", () => {
  it.each([
    [
      "an error with a message",
      '{"error":"uk.org.orangesquash.dp2.ModelFailed","parameters":{"message":"disabled"}}',
      "uk.org.orangesquash.dp2.ModelFailed: disabled",
    ],
    [
      "an error with a numeric id",
      '{"error":"uk.org.orangesquash.dp2.NoSuchJob","parameters":{"id":4}}',
      "uk.org.orangesquash.dp2.NoSuchJob: id=4",
    ],
    [
      "an error with a field other than a message",
      '{"error":"uk.org.orangesquash.dp2.ModelRequired","parameters":{"effect":"depth-map"}}',
      "uk.org.orangesquash.dp2.ModelRequired: effect=depth-map",
    ],
    [
      "an error without parameters",
      '{"error":"org.varlink.service.MethodNotFound"}',
      "org.varlink.service.MethodNotFound",
    ],
  ])("throws for %s", (_case, raw, expected) => {
    let thrown: unknown = null;
    try {
      decodeReply("SetModel", raw);
    } catch (err) {
      thrown = err;
    }
    expect([
      thrown instanceof VarlinkReplyError,
      thrown instanceof Error ? thrown.message : thrown,
    ]).toStrictEqual([true, expected]);
  });

  it.each([null, "", new Uint8Array()])("rejects an empty reply %o", (raw) => {
    expect(() => decodeReply("SetModel", raw)).toThrow(
      new Error("Empty Varlink reply for SetModel"),
    );
  });
});
