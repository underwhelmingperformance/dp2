// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { keepWatching } from "../src/watch.js";
import { flushMicrotasks } from "./fakes.js";
import { fireTimers } from "./stubs/glib.js";

it("opens the stream again after it fails, until cancelled", async () => {
  let cancelled = false;
  let calls = 0;
  const watching = keepWatching(
    () => {
      calls += 1;
      return Promise.reject(new Error("daemon restarted"));
    },
    { is_cancelled: () => cancelled },
  );

  await flushMicrotasks();
  const beforeRetry = calls;
  fireTimers();
  await flushMicrotasks();
  const afterRetry = calls;
  cancelled = true;
  fireTimers();
  await watching;

  expect([beforeRetry, afterRetry, calls]).toStrictEqual([1, 2, 2]);
});
