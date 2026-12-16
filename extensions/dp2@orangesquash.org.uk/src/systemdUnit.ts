// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

import { logFailure } from "./log.js";
import type { UnitStateSource } from "./presence.js";

const SYSTEMD = "org.freedesktop.systemd1";
const MANAGER_PATH = "/org/freedesktop/systemd1";
const MANAGER = "org.freedesktop.systemd1.Manager";
const UNIT = "org.freedesktop.systemd1.Unit";
const ALREADY_SUBSCRIBED = "org.freedesktop.systemd1.AlreadySubscribed";

/** Calls `method` on the systemd manager and returns its reply. */
function callManager(
  method: string,
  parameters: GLib.Variant | null,
  replyType: GLib.VariantType | null,
  cancellable: Gio.Cancellable,
): Promise<GLib.Variant> {
  const connection = Gio.DBus.session;
  return new Promise((resolve, reject) => {
    connection.call(
      SYSTEMD,
      MANAGER_PATH,
      MANAGER,
      method,
      parameters,
      replyType,
      Gio.DBusCallFlags.NONE,
      -1,
      cancellable,
      (_source, res) => {
        try {
          resolve(connection.call_finish(res));
        } catch (err) {
          reject(err);
        }
      },
    );
  });
}

/**
 * Asks systemd to send unit signals to GNOME Shell's session bus connection.
 * The connection lasts as long as GNOME Shell, so an earlier enabling of the
 * extension may already have subscribed it. systemd then returns
 * `AlreadySubscribed`, and the signals still arrive.
 */
export async function subscribe(cancellable: Gio.Cancellable): Promise<void> {
  try {
    await callManager("Subscribe", null, null, cancellable);
  } catch (err) {
    if (
      !(err instanceof GLib.Error) ||
      Gio.DBusError.get_remote_error(err) !== ALREADY_SUBSCRIBED
    ) {
      throw err;
    }
  }
}

/** Creates a proxy for the systemd unit object at `path`. */
function unitProxy(
  path: string,
  cancellable: Gio.Cancellable,
): Promise<Gio.DBusProxy> {
  return new Promise((resolve, reject) => {
    Gio.DBusProxy.new(
      Gio.DBus.session,
      Gio.DBusProxyFlags.NONE,
      null,
      SYSTEMD,
      path,
      UNIT,
      cancellable,
      (_source, res) => {
        try {
          resolve(Gio.DBusProxy.new_finish(res));
        } catch (err) {
          reject(err);
        }
      },
    );
  });
}

/**
 * Follows the `ActiveState` of a systemd user unit through the systemd
 * manager on the session bus.
 */
export class SystemdUnit implements UnitStateSource {
  private readonly unit: string;

  constructor(unit: string) {
    this.unit = unit;
  }

  follow(onChange: (activeState: string) => void): () => void {
    const cancellable = new Gio.Cancellable();
    let disconnect: (() => void) | null = null;
    this.proxy(cancellable)
      .then((proxy) => {
        if (cancellable.is_cancelled()) {
          return;
        }
        const report = (): void => {
          const state = proxy.get_cached_property("ActiveState");
          if (state) {
            onChange(state.unpack() as string);
          }
        };
        const handler = proxy.connect("g-properties-changed", report);
        disconnect = () => proxy.disconnect(handler);
        report();
      })
      .catch((err: unknown) => {
        if (!cancellable.is_cancelled()) {
          logFailure(err, `dp2 could not follow the ${this.unit} unit`);
        }
      });
    return () => {
      cancellable.cancel();
      disconnect?.();
    };
  }

  private async proxy(cancellable: Gio.Cancellable): Promise<Gio.DBusProxy> {
    // systemd sends units' PropertiesChanged signals only to subscribed
    // clients. The subscription belongs to GNOME Shell's whole bus
    // connection, so it is not cancelled when this follower stops: other code
    // in the shell may rely on it.
    await subscribe(cancellable);
    const reply = await callManager(
      "LoadUnit",
      new GLib.Variant("(s)", [this.unit]),
      new GLib.VariantType("(o)"),
      cancellable,
    );
    const [path] = reply.deepUnpack() as [string];
    return unitProxy(path, cancellable);
  }
}
