// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GLib from "gi://GLib";

/**
 * Calls `tick` every `intervalMs` milliseconds between `start()` and
 * `stop()`. A tick that falls due while the previous call is still running is
 * skipped, so a slow daemon never has more than one poll outstanding.
 * Rejections from `tick` are ignored, which keeps polling going while the
 * daemon restarts.
 */
export class Poller {
  private readonly intervalMs: number;
  private readonly tick: () => Promise<void>;
  private timerId: number;
  private inFlight: boolean;

  constructor(intervalMs: number, tick: () => Promise<void>) {
    this.intervalMs = intervalMs;
    this.tick = tick;
    this.timerId = 0;
    this.inFlight = false;
  }

  start(): void {
    this.stop();
    this.timerId = GLib.timeout_add(
      GLib.PRIORITY_DEFAULT,
      this.intervalMs,
      () => {
        if (!this.inFlight) {
          this.inFlight = true;
          this.tick()
            .catch(() => {})
            .finally(() => {
              this.inFlight = false;
            });
        }
        return GLib.SOURCE_CONTINUE;
      },
    );
  }

  stop(): void {
    if (this.timerId !== 0) {
      GLib.source_remove(this.timerId);
      this.timerId = 0;
    }
  }
}
