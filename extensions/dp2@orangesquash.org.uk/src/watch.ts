// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

/** How long to wait before opening a failed stream again, at first. */
const FIRST_RETRY_MS = 1000;
/** The longest wait between two attempts to open a stream. */
const LONGEST_RETRY_MS = 30_000;
/**
 * A stream that ran at least this long before it failed was working, so the
 * next attempt waits only {@link FIRST_RETRY_MS} again.
 */
const HEALTHY_STREAM_MS = 10_000;

/** A stream of replies from the daemon that runs until `cancellable` ends it. */
export type DaemonStream = (cancellable: Gio.Cancellable) => Promise<void>;

/**
 * Follows several of the daemon's streams between `start` and `stop`. When a
 * stream ends or fails, for example because the daemon restarted, it is
 * opened again after a wait that doubles with each failure in a row, up to
 * 30 s. `stop` cancels the streams and removes the pending retries.
 */
export class DaemonWatcher {
  private readonly streams: DaemonStream[];
  private readonly onError: (err: unknown) => void;
  private readonly retries: Set<number>;
  private cancellable: Gio.Cancellable | null;

  constructor(streams: DaemonStream[], onError: (err: unknown) => void) {
    this.streams = streams;
    this.onError = onError;
    this.retries = new Set();
    this.cancellable = null;
  }

  start(): void {
    this.stop();
    const cancellable = new Gio.Cancellable();
    this.cancellable = cancellable;
    for (const stream of this.streams) {
      this.open(stream, cancellable, FIRST_RETRY_MS);
    }
  }

  stop(): void {
    this.cancellable?.cancel();
    this.cancellable = null;
    for (const retry of this.retries) {
      GLib.source_remove(retry);
    }
    this.retries.clear();
  }

  private open(
    stream: DaemonStream,
    cancellable: Gio.Cancellable,
    wait: number,
  ): void {
    const opened = Date.now();
    stream(cancellable)
      .catch((err: unknown) => {
        if (!cancellable.is_cancelled()) {
          this.onError(err);
        }
      })
      .finally(() => {
        if (cancellable.is_cancelled()) {
          return;
        }
        const healthy = Date.now() - opened >= HEALTHY_STREAM_MS;
        const next = healthy ? FIRST_RETRY_MS : wait;
        const retry = GLib.timeout_add(GLib.PRIORITY_DEFAULT, next, () => {
          this.retries.delete(retry);
          this.open(stream, cancellable, Math.min(next * 2, LONGEST_RETRY_MS));
          return GLib.SOURCE_REMOVE;
        });
        this.retries.add(retry);
      });
  }
}
