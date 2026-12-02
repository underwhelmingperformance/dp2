// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Cogl from "gi://Cogl";
import Gio from "gi://Gio";

import type { OpenPreview } from "./nativePreview.js";
import type { Dp2Client } from "./client.js";
import type { Replies } from "./generated/wire.js";
import { PREVIEW_WIDTH } from "./previewWidth.js";
import { DaemonPresenceMonitor, type UnitStateSource } from "./presence.js";
import type { DaemonEvent } from "./state.js";
import { type DaemonStream, DaemonWatcher } from "./watch.js";

interface NativePreview {
  load(): Promise<OpenPreview | null>;
  present(texture: Cogl.Texture | null): void;
}

/**
 * Follows status, models and sources while the daemon's systemd unit runs.
 * The link also follows the output preview while the menu is open.
 * The effects are fixed for each daemon run, so the link lists them each
 * time it opens the status stream.
 *
 * A request to the daemon's socket makes systemd start the daemon. The link
 * sends one such request when it starts and finds the unit stopped, so the
 * daemon runs whenever the extension does, and a camera that was left on is
 * listed again. The streams stay closed while the unit is stopped, so a
 * daemon that is stopped afterwards stays stopped until a request from the
 * user starts it.
 */
export class DaemonLink {
  private readonly client: Dp2Client;
  private readonly onEvent: (event: DaemonEvent) => void;
  private readonly onFailure: (err: unknown) => void;
  private readonly watcher: DaemonWatcher;
  private readonly previewWatcher: DaemonWatcher;
  private readonly presence: DaemonPresenceMonitor;
  private previewWanted = false;
  private running = false;
  /** Cancels the request that starts the daemon, while the link runs. */
  private activation: Gio.Cancellable | null = null;

  constructor(
    client: Dp2Client,
    unit: UnitStateSource,
    onEvent: (event: DaemonEvent) => void,
    onFailure: (err: unknown) => void,
    native?: NativePreview,
  ) {
    this.client = client;
    this.onEvent = onEvent;
    this.onFailure = onFailure;
    this.watcher = new DaemonWatcher(daemonStreams(client, onEvent), onFailure);
    this.previewWatcher = new DaemonWatcher(
      [previewStream(client, onEvent, native)],
      onFailure,
    );
    this.presence = new DaemonPresenceMonitor(unit, {
      running: () => this.started(),
      starting: () => this.left("starting"),
      stopped: () => this.left("stopped"),
    });
  }

  start(): void {
    this.activation = new Gio.Cancellable();
    this.presence.start();
  }

  stop(): void {
    this.activation?.cancel();
    this.activation = null;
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
  }

  /** The daemon does not serve its interface: it is stopped or starting. */
  private left(presence: "starting" | "stopped"): void {
    this.running = false;
    this.watcher.stop();
    this.updatePreview();
    this.onEvent({ kind: presence });
    if (presence === "stopped") {
      this.activate();
    }
  }

  /**
   * Sends the request that starts the daemon, at most once for each time
   * the link starts.
   */
  private activate(): void {
    const cancellable = this.activation;
    if (cancellable === null || cancellable.is_cancelled()) {
      return;
    }
    this.activation = null;
    this.client
      .call("GetStatus", {}, cancellable, null)
      .catch((err: unknown) => {
        if (!cancellable.is_cancelled()) {
          this.onFailure(err);
        }
      });
  }
}

/** The streams of the daemon's status, models and sources. */
function daemonStreams(
  client: Dp2Client,
  onEvent: (event: DaemonEvent) => void,
): DaemonStream[] {
  return [
    async (cancellable) => {
      // The watcher opens this stream again when it fails, so a failed
      // ListEffects call is retried with it.
      const { effects } = await client.call("ListEffects", {}, cancellable);
      onEvent({ kind: "effects", effects });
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
  native: NativePreview | undefined,
): DaemonStream {
  let loaded: Promise<OpenPreview | null> | undefined;
  return async (cancellable) => {
    if (native !== undefined) {
      loaded ??= native.load();
      const open = await loaded;
      if (open !== null && !cancellable.is_cancelled()) {
        const failure = await followNativePreview(
          client,
          cancellable,
          open,
          native.present,
        );
        if (failure === undefined || cancellable.is_cancelled()) {
          return;
        }
        console.log(`dp2: using byte previews because ${failure}`);
      }
    }
    if (!cancellable.is_cancelled()) {
      await client.follow(
        "WatchPreview",
        { stage: "output", max_width: PREVIEW_WIDTH },
        ({ frame }) => onEvent({ kind: "preview", frame }),
        cancellable,
      );
    }
  };
}

function previewPlayback(open: OpenPreview, present: NativePreview["present"]) {
  let closeStream: (() => void) | undefined;
  const close = () => {
    const closing = closeStream;
    closeStream = undefined;
    if (closing === undefined) {
      return;
    }
    try {
      present(null);
    } finally {
      closing();
    }
  };
  const update = (
    { stream, frame }: Replies["WatchPreview"],
    cancellable: Gio.Cancellable,
    failed: (message: string) => void,
  ): void => {
    close();
    if (cancellable.is_cancelled()) {
      return;
    }
    if (stream === null) {
      if (frame !== null) {
        throw new Error(
          "the daemon returned a byte preview to a stream request",
        );
      }
      return;
    }
    closeStream = open(
      stream,
      (texture) => {
        if (!cancellable.is_cancelled()) {
          present(texture);
        }
      },
      failed,
    );
    if (cancellable.is_cancelled()) {
      close();
    }
  };
  return { update, close };
}

async function followNativePreview(
  client: Dp2Client,
  parent: Gio.Cancellable,
  open: OpenPreview,
  present: NativePreview["present"],
): Promise<string | undefined> {
  const cancellable = new Gio.Cancellable();
  const playback = previewPlayback(open, present);
  let failure: string | undefined;
  const cancel = parent.connect(() => {
    try {
      playback.close();
    } finally {
      cancellable.cancel();
    }
  });
  try {
    await client.follow(
      "WatchPreview",
      { stage: "output", stream: true },
      (reply) =>
        playback.update(reply, cancellable, (message) => {
          failure = message;
          cancellable.cancel();
          playback.close();
        }),
      cancellable,
    );
  } catch (error) {
    failure ??= String(error);
  } finally {
    try {
      playback.close();
    } finally {
      if (cancel !== 0) {
        parent.disconnect(cancel);
      }
    }
  }
  return failure;
}
