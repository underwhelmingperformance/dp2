// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { DBusConnection } from "./dbus.js";

export { answerSessionCalls } from "./dbus.js";

/**
 * Stand-in for the parts of `gi://Gio` that the tested modules use at run
 * time. The Unix socket connector is replaced in the tests. Calls on the
 * session bus go to the function set with `answerSessionCalls`.
 */
export class Cancellable {
  private cancelled = false;
  private nextHandler = 1;
  private readonly handlers = new Map<number, () => void>();

  cancel(): void {
    if (this.cancelled) {
      return;
    }
    this.cancelled = true;
    for (const callback of this.handlers.values()) {
      callback();
    }
  }

  connect(callback: () => void): number {
    if (this.cancelled) {
      callback();
      return 0;
    }
    const id = this.nextHandler;
    this.nextHandler += 1;
    this.handlers.set(id, callback);
    return id;
  }

  disconnect(id: number): void {
    this.handlers.delete(id);
  }

  is_cancelled(): boolean {
    return this.cancelled;
  }
}

export const DBus = { session: new DBusConnection() };
export const DBusCallFlags = { NONE: 0 };

/**
 * Reads the D-Bus error name from a GDBus error message, which GIO formats
 * as `GDBus.Error:<name>: <message>`.
 */
export const DBusError = {
  get_remote_error(error: { message: string }): string | null {
    return /^GDBus\.Error:([^:\s]+):/u.exec(error.message)?.[1] ?? null;
  },
};

export default { Cancellable, DBus, DBusCallFlags, DBusError };
