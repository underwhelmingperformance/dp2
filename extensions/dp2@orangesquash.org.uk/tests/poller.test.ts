// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { afterEach, expect, it } from "vitest";

import { Poller } from "../src/poller.js";
import { activeTimers, fireTimers } from "./stubs/glib.js";

interface Deferred {
  promise: Promise<void>;
  resolve: () => void;
}

function deferred(): Deferred {
  const handle: Deferred = { promise: Promise.resolve(), resolve: () => {} };
  handle.promise = new Promise<void>((done) => {
    handle.resolve = done;
  });
  return handle;
}

/** Lets the promise callbacks queued by a finished poll run. */
async function flushMicrotasks(): Promise<void> {
  for (let turn = 0; turn < 10; turn += 1) {
    await Promise.resolve();
  }
}

const pollers: Poller[] = [];

function startPoller(tick: () => Promise<void>): Poller {
  const poller = new Poller(250, tick);
  pollers.push(poller);
  poller.start();
  return poller;
}

afterEach(() => {
  for (const poller of pollers.splice(0)) {
    poller.stop();
  }
});

it("skips ticks while the previous poll is still running", async () => {
  const pending = [deferred(), deferred()];
  let calls = 0;
  startPoller(() => {
    const call = pending[calls];
    calls += 1;
    return call?.promise ?? Promise.resolve();
  });

  fireTimers();
  fireTimers();
  fireTimers();
  const whileFirstPending = calls;
  pending[0]?.resolve();
  await flushMicrotasks();
  fireTimers();

  expect([whileFirstPending, calls]).toStrictEqual([1, 2]);
});

it("keeps polling after a failed poll", async () => {
  let calls = 0;
  startPoller(() => {
    calls += 1;
    return Promise.reject(new Error("daemon restarting"));
  });

  fireTimers();
  await flushMicrotasks();
  fireTimers();

  expect(calls).toBe(2);
});

it("removes its timer when stopped and replaces it when restarted", () => {
  const poller = startPoller(() => Promise.resolve());

  poller.start();
  const afterRestart = activeTimers();
  poller.stop();

  expect([afterRestart, activeTimers()]).toStrictEqual([1, 0]);
});
