// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { afterEach, expect, it } from "vitest";

import { DaemonWatcher } from "../src/watch.js";
import { flushMicrotasks } from "./fakes.js";
import { activeTimers, fireTimers } from "./stubs/glib.js";

const watchers: DaemonWatcher[] = [];

afterEach(() => {
  for (const watcher of watchers.splice(0)) {
    watcher.stop();
  }
});

it("opens a failed stream again, reports each failure, and stops retrying when stopped", async () => {
  const errors: unknown[] = [];
  let opened = 0;
  const watcher = new DaemonWatcher(
    [
      () => {
        opened += 1;
        return Promise.reject(new Error("daemon restarted"));
      },
    ],
    (err) => errors.push(err),
  );
  watchers.push(watcher);

  watcher.start();
  await flushMicrotasks();
  const retriesAfterFailure = activeTimers();
  fireTimers();
  await flushMicrotasks();
  const openedAfterRetry = opened;
  watcher.stop();
  const retriesAfterStop = activeTimers();

  expect([
    retriesAfterFailure,
    openedAfterRetry,
    errors.map((err) => (err instanceof Error ? err.message : err)),
    retriesAfterStop,
  ]).toStrictEqual([1, 2, ["daemon restarted", "daemon restarted"], 0]);
});
