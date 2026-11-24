// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import type {
  ModelMenuActions,
  ModelMenuState,
  ModelMenuView,
} from "./models.js";

function modelGIcon(extensionPath: string, iconName: string): Gio.Icon {
  const iconPath = GLib.build_filenamev([
    extensionPath,
    "icons",
    `${iconName}.svg`,
  ]);
  return Gio.icon_new_for_string(iconPath);
}

/**
 * Draws the Model submenu. The view rebuilds the submenu only when its rows
 * change. Otherwise it updates labels and check marks in place, because the
 * controller redraws on every job update and a rebuild would drop keyboard
 * focus and could lose a click.
 */
export class GnomeModelMenuView implements ModelMenuView {
  private readonly modelMenu: PopupMenu.PopupSubMenuMenuItem;
  private readonly extensionPath: () => string;
  private readonly actions: ModelMenuActions;
  private items: Map<string, PopupMenu.PopupImageMenuItem>;
  private layout: string | null;

  constructor(
    modelMenu: PopupMenu.PopupSubMenuMenuItem,
    extensionPath: () => string,
    actions: ModelMenuActions,
  ) {
    this.modelMenu = modelMenu;
    this.extensionPath = extensionPath;
    this.actions = actions;
    this.items = new Map();
    this.layout = null;
  }

  render(state: ModelMenuState): void {
    this.modelMenu.visible = state.rows.length > 0;
    this.modelMenu.label.text = state.title;
    if (state.activeIconName) {
      this.modelMenu.icon.gicon = modelGIcon(
        this.extensionPath(),
        state.activeIconName,
      );
    } else {
      this.modelMenu.icon.icon_name = "applications-science-symbolic";
    }

    const layout = JSON.stringify([
      state.rows.map((row) => row.id),
      state.cancels,
    ]);
    if (layout !== this.layout) {
      this.rebuild(state);
      this.layout = layout;
      return;
    }
    for (const row of state.rows) {
      const item = this.items.get(row.id);
      if (item) {
        item.label.text = row.label;
        item.setOrnament(
          row.active ? PopupMenu.Ornament.CHECK : PopupMenu.Ornament.NONE,
        );
      }
    }
  }

  private rebuild(state: ModelMenuState): void {
    const menu = this.modelMenu.menu;
    menu.removeAll();
    this.items = new Map();
    if (state.rows.length === 0) {
      return;
    }

    for (const row of state.rows) {
      const item = new PopupMenu.PopupImageMenuItem(
        row.label,
        modelGIcon(this.extensionPath(), row.iconName),
      );
      item.setOrnament(
        row.active ? PopupMenu.Ornament.CHECK : PopupMenu.Ornament.NONE,
      );
      item.connect("activate", () => this.actions.select(row.id));
      menu.addMenuItem(item);
      this.items.set(row.id, item);
    }

    menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
    for (const cancel of state.cancels) {
      const item = new PopupMenu.PopupImageMenuItem(
        cancel.label,
        "process-stop-symbolic",
      );
      item.connect("activate", () => this.actions.cancel(cancel.jobId));
      menu.addMenuItem(item);
    }
    const refreshItem = new PopupMenu.PopupImageMenuItem(
      "Refresh Models",
      "view-refresh-symbolic",
    );
    refreshItem.connect("activate", () => this.actions.refresh());
    menu.addMenuItem(refreshItem);
  }
}
