// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import type { Dp2Client } from "./client.js";
import { PREVIEW_WIDTH } from "./previewWidth.js";
import { DaemonPresenceMonitor, type UnitStateSource } from "./presence.js";
import type { DaemonEvent } from "./state.js";
import { type DaemonStream, DaemonWatcher } from "./watch.js";

/**
 * Follows the daemon while its systemd unit runs: its status, its models and
 * its sources, and the output preview while `followPreview` asks for it. The
 * effects do not change while the daemon runs, so the link lists them once
 * whenever the daemon starts.
 *
 * The streams stay closed while the unit is stopped, because opening the
 * socket would start the daemon through socket activation.
 */
export class DaemonLink {
  private readonly client: Dp2Client;
  private readonly onEvent: (event: DaemonEvent) => void;
  private readonly onFailure: (err: unknown) => void;
  private readonly cancellable: Gio.Cancellable;
  private readonly watcher: DaemonWatcher;
  private readonly previewWatcher: DaemonWatcher;
  private readonly presence: DaemonPresenceMonitor;
  private previewWanted = false;
  private running = false;

  constructor(
    client: Dp2Client,
    unit: UnitStateSource,
    onEvent: (event: DaemonEvent) => void,
    onFailure: (err: unknown) => void,
    cancellable: Gio.Cancellable,
  ) {
    this.client = client;
    this.onEvent = onEvent;
    this.onFailure = onFailure;
    this.cancellable = cancellable;
    this.watcher = new DaemonWatcher(daemonStreams(client, onEvent), onFailure);
    this.previewWatcher = new DaemonWatcher(
      [previewStream(client, onEvent)],
      onFailure,
    );
    this.presence = new DaemonPresenceMonitor(unit, {
      running: () => this.started(),
      stopped: () => this.stopped(),
    });
  }

  start(): void {
    this.presence.start();
  }

  stop(): void {
    this.presence.stop();
    this.watcher.stop();
    this.previewWatcher.stop();
  }

  /** Follows the output preview while `wanted` and the daemon runs. */
  followPreview(wanted: boolean): void {
    this.previewWanted = wanted;
    this.updatePreview();
  }

  private updatePreview(): void {
    if (this.previewWanted && this.running) {
      this.previewWatcher.start();
      return;
    }
    this.previewWatcher.stop();
    this.onEvent({ kind: "preview", frame: null });
  }

  private started(): void {
    this.running = true;
    this.onEvent({ kind: "started" });
    this.watcher.start();
    this.updatePreview();
    this.client
      .call("ListEffects", {}, this.cancellable)
      .then(({ effects }) => this.onEvent({ kind: "effects", effects }))
      .catch((err: unknown) => {
        if (!this.cancellable.is_cancelled()) {
          this.onFailure(err);
        }
      });
  }

  private stopped(): void {
    this.running = false;
    this.watcher.stop();
    this.updatePreview();
    this.onEvent({ kind: "stopped" });
  }
}

/** The streams of the daemon's status, models and sources. */
function daemonStreams(
  client: Dp2Client,
  onEvent: (event: DaemonEvent) => void,
): DaemonStream[] {
  return [
    async (cancellable) => {
      await client.follow(
        "WatchStatus",
        {},
        ({ status }) => onEvent({ kind: "status", status }),
        cancellable,
      );
    },
    async (cancellable) => {
      await client.follow(
        "WatchModels",
        {},
        (models) => onEvent({ kind: "models", models }),
        cancellable,
      );
    },
    async (cancellable) => {
      await client.follow(
        "WatchSources",
        {},
        ({ sources }) => onEvent({ kind: "sources", sources }),
        cancellable,
      );
    },
  ];
}

/** The stream of the output preview. */
function previewStream(
  client: Dp2Client,
  onEvent: (event: DaemonEvent) => void,
): DaemonStream {
  return async (cancellable) => {
    await client.follow(
      "WatchPreview",
      { stage: "output", max_width: PREVIEW_WIDTH },
      ({ frame }) => onEvent({ kind: "preview", frame }),
      cancellable,
    );
  };
}
