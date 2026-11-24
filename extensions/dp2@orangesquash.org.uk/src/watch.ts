// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

/** How long to wait before opening a stream again after it ended. */
const RETRY_MS = 1000;

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => {
    GLib.timeout_add(GLib.PRIORITY_DEFAULT, ms, () => {
      resolve();
      return GLib.SOURCE_REMOVE;
    });
  });
}

/**
 * Runs `watch`, which follows a stream of replies from the daemon, until
 * `cancellable` is cancelled. When the stream ends or fails, for example
 * because the daemon restarted, `watch` runs again a second later.
 */
export async function keepWatching(
  watch: () => Promise<void>,
  cancellable: Pick<Gio.Cancellable, "is_cancelled">,
): Promise<void> {
  while (!cancellable.is_cancelled()) {
    try {
      await watch();
    } catch {
      // The stream failed. Open it again below unless cancelled.
    }
    if (cancellable.is_cancelled()) {
      return;
    }
    await delay(RETRY_MS);
  }
}

/**
 * Follows several of the daemon's streams between `start` and `stop`. Each
 * stream is opened again when it ends, until `stop`.
 */
export class DaemonWatcher {
  private readonly streams: ((cancellable: Gio.Cancellable) => Promise<void>)[];
  private cancellable: Gio.Cancellable | null;

  constructor(streams: ((cancellable: Gio.Cancellable) => Promise<void>)[]) {
    this.streams = streams;
    this.cancellable = null;
  }

  start(): void {
    this.stop();
    const cancellable = new Gio.Cancellable();
    this.cancellable = cancellable;
    for (const stream of this.streams) {
      void keepWatching(() => stream(cancellable), cancellable);
    }
  }

  stop(): void {
    this.cancellable?.cancel();
    this.cancellable = null;
  }
}
