// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { afterEach, expect, it, vi } from "vitest";

import { logFailure } from "../src/log.js";

afterEach(() => {
  vi.unstubAllGlobals();
});

const failure = new Error("socket closed");

it.each([
  ["an error", failure, failure],
  ["a string", "socket closed", new Error("socket closed")],
  ["undefined", undefined, new Error("undefined")],
])("logs %s as an object", (_case, err, expected) => {
  const logged: unknown[][] = [];
  vi.stubGlobal("logError", (...args: unknown[]) => logged.push(args));

  logFailure(err, "dp2: start_camera");

  expect(logged).toStrictEqual([[expected, "dp2: start_camera"]]);
});
