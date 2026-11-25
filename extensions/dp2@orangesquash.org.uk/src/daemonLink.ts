// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import {
  type DaemonPresence,
  DaemonPresenceMonitor,
  type UnitStateSource,
} from "./presence.js";
import type { EffectInfo, SourceDeviceInfo, StatusSnapshot } from "./types.js";
import { type DaemonStream, DaemonWatcher } from "./watch.js";

/** The daemon calls that a {@link DaemonLink} makes. */
export interface DaemonLinkClient {
  watchStatus(
    onUpdate: (status: StatusSnapshot) => void,
    cancellable: Gio.Cancellable | null,
  ): Promise<void>;
  watchSources(
    onUpdate: (sources: SourceDeviceInfo[]) => void,
    cancellable: Gio.Cancellable | null,
  ): Promise<void>;
  listEffects(cancellable: Gio.Cancellable | null): Promise<EffectInfo[]>;
}

/** What a {@link DaemonLink} reports. */
export interface DaemonLinkHandlers {
  status(status: StatusSnapshot): void;
  sources(sources: SourceDeviceInfo[]): void;
  effects(effects: EffectInfo[]): void;
  started(): void;
  stopped(): void;
  failed(action: string, err: unknown): void;
}

/**
 * Follows the daemon while its systemd unit runs: its status, its sources,
 * and any further `streams`, such as the models. The effects do not change
 * while the daemon runs, so the link lists them once whenever the daemon
 * starts.
 *
 * The streams stay closed while the unit is stopped, because opening the
 * socket would start the daemon through socket activation.
 */
export class DaemonLink {
  private readonly client: DaemonLinkClient;
  private readonly handlers: DaemonLinkHandlers;
  private readonly cancellable: Gio.Cancellable;
  private readonly watcher: DaemonWatcher;
  private readonly presence: DaemonPresenceMonitor;

  constructor(
    client: DaemonLinkClient,
    unit: UnitStateSource,
    streams: DaemonStream[],
    handlers: DaemonLinkHandlers,
    cancellable: Gio.Cancellable,
  ) {
    this.client = client;
    this.handlers = handlers;
    this.cancellable = cancellable;
    this.watcher = new DaemonWatcher(
      [
        (c) => client.watchStatus((status) => handlers.status(status), c),
        (c) => client.watchSources((sources) => handlers.sources(sources), c),
        ...streams,
      ],
      (err) => handlers.failed("follow the daemon", err),
    );
    this.presence = new DaemonPresenceMonitor(unit, {
      running: () => this.started(),
      stopped: () => this.stopped(),
    });
  }

  /** Whether the daemon runs, or `null` until its unit's state is known. */
  get daemonPresence(): DaemonPresence | null {
    return this.presence.current;
  }

  start(): void {
    this.presence.start();
  }

  stop(): void {
    this.presence.stop();
    this.watcher.stop();
  }

  private started(): void {
    this.watcher.start();
    this.client
      .listEffects(this.cancellable)
      .then((effects) => this.handlers.effects(effects))
      .catch((err: unknown) => {
        if (!this.cancellable.is_cancelled()) {
          this.handlers.failed("list the effects", err);
        }
      });
    this.handlers.started();
  }

  private stopped(): void {
    this.watcher.stop();
    this.handlers.stopped();
  }
}
