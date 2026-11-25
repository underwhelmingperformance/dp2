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

  cancel(): void {
    this.cancelled = true;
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
