// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";
import * as Main from "resource:///org/gnome/shell/ui/main.js";
import * as MessageTray from "resource:///org/gnome/shell/ui/messageTray.js";

/** Posts the extension's notifications from one message tray source. */
export class Notifier {
  private source: MessageTray.Source | null = null;

  /** Posts a notification. Clicking it calls `activated`, if given. */
  notify(title: string, body: string, activated: (() => void) | null): void {
    const source = this.ensureSource();
    const notification = new MessageTray.Notification({ source, title, body });
    if (activated !== null) {
      notification.connect("activated", activated);
    }
    source.addNotification(notification);
  }

  destroy(): void {
    this.source?.destroy(MessageTray.NotificationDestroyedReason.SOURCE_CLOSED);
    this.source = null;
  }

  private ensureSource(): MessageTray.Source {
    if (this.source !== null) {
      return this.source;
    }
    const source = new MessageTray.Source({
      title: _("Depth Camera"),
      iconName: "camera-web-symbolic",
    });
    source.connect("destroy", () => {
      this.source = null;
    });
    Main.messageTray.add(source);
    this.source = source;
    return source;
  }
}
