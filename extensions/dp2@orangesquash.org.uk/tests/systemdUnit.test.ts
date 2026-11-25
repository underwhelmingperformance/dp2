// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import { describe, expect, it } from "vitest";

import { answerSessionCalls } from "./stubs/gio.js";
import { Error as GError } from "./stubs/glib.js";
import { subscribe } from "../src/systemdUnit.js";

describe("subscribe", () => {
  it.each<[string, Error | null, string]>([
    ["succeeds", null, "subscribed"],
    [
      "is already subscribed",
      new GError(
        "GDBus.Error:org.freedesktop.systemd1.AlreadySubscribed: Client is already subscribed.",
      ),
      "subscribed",
    ],
    [
      "fails for another reason",
      new GError(
        "GDBus.Error:org.freedesktop.DBus.Error.AccessDenied: Access denied",
      ),
      "GDBus.Error:org.freedesktop.DBus.Error.AccessDenied: Access denied",
    ],
  ])("when Subscribe %s", async (_case, error, expected) => {
    const methods: string[] = [];
    answerSessionCalls((method) => {
      methods.push(method);
      return error ? Promise.reject(error) : Promise.resolve(null);
    });

    const outcome = await subscribe(new Gio.Cancellable()).then(
      () => "subscribed",
      (err: unknown) => (err as Error).message,
    );

    expect({ methods, outcome }).toStrictEqual({
      methods: ["Subscribe"],
      outcome: expected,
    });
  });
});
