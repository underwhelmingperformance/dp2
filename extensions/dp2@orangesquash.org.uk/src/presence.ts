// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/** The systemd user unit that runs the daemon. Socket activation starts it. */
export const DAEMON_UNIT = "dp2.service";

/** Whether the daemon is running, or on its way to running. */
export type DaemonPresence = "running" | "starting" | "stopped";

/**
 * Maps a systemd `ActiveState` to whether the daemon is running. A unit that
 * is activating does not serve its interface yet.
 */
export function presenceOf(activeState: string): DaemonPresence {
  switch (activeState) {
    case "active":
    case "reloading":
      return "running";
    case "activating":
      return "starting";
    default:
      return "stopped";
  }
}

/** Reports a systemd unit's `ActiveState` as it changes. */
export interface UnitStateSource {
  /**
   * Calls `onChange` with the unit's current `ActiveState` and with each
   * later one, until the returned function is called.
   */
  follow(onChange: (activeState: string) => void): () => void;
}

/** What happens when the daemon's presence changes. */
export interface PresenceHandlers {
  running(): void;
  starting(): void;
  stopped(): void;
}

/**
 * Follows whether the daemon runs, from its systemd unit, and calls the
 * handler of the new presence when that changes. The first state counts as a
 * change, so exactly one handler runs when the monitor starts.
 */
export class DaemonPresenceMonitor {
  private readonly source: UnitStateSource;
  private readonly handlers: PresenceHandlers;
  private presence: DaemonPresence | null;
  private unfollow: (() => void) | null;

  constructor(source: UnitStateSource, handlers: PresenceHandlers) {
    this.source = source;
    this.handlers = handlers;
    this.presence = null;
    this.unfollow = null;
  }

  /** The daemon's presence, or `null` until the unit's state is known. */
  get current(): DaemonPresence | null {
    return this.presence;
  }

  start(): void {
    this.stop();
    this.unfollow = this.source.follow((activeState) =>
      this.apply(presenceOf(activeState)),
    );
  }

  stop(): void {
    this.unfollow?.();
    this.unfollow = null;
    this.presence = null;
  }

  private apply(presence: DaemonPresence): void {
    if (presence === this.presence) {
      return;
    }
    this.presence = presence;
    this.handlers[presence]();
  }
}
