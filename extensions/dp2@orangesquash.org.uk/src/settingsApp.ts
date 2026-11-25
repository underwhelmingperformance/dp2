// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

const APP_ID = "uk.org.orangesquash.dp2.Settings";
const APP_PATH = "/uk/org/orangesquash/dp2/Settings";

/** A page of the settings window. */
export type SettingsPage = "effects" | "input" | "models";

/**
 * Opens the settings window on `page`. The application is D-Bus activatable,
 * so D-Bus starts it if it is not running, and its `show-page` action
 * presents the window.
 */
export function openSettings(page: SettingsPage): void {
  Gio.DBusActionGroup.get(Gio.DBus.session, APP_ID, APP_PATH).activate_action(
    "show-page",
    new GLib.Variant("s", page),
  );
}
