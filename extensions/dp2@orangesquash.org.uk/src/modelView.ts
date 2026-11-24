// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";
import * as Main from "resource:///org/gnome/shell/ui/main.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import type {
  ModelMenuActions,
  ModelMenuState,
  ModelMenuView,
} from "./modelState.js";
import { ModelMenuController, type ModelMenuHost } from "./models.js";
import type { ModelJob } from "./types.js";

const NOTIFICATION_TITLE = "Depth Pro 2 Camera";

/**
 * Model jobs that this extension started and has not yet reported. The
 * module lives as long as GNOME Shell, so the map outlives the indicator,
 * which locking the screen destroys.
 */
const startedJobs = new Map<number, ModelJob>();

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
  private refreshItem: PopupMenu.PopupImageMenuItem | null;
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
    this.refreshItem = null;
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
      state.removals,
      state.notice,
    ]);
    if (layout !== this.layout) {
      this.rebuild(state);
      this.layout = layout;
    }
    for (const row of state.rows) {
      const item = this.items.get(row.id);
      if (item) {
        item.label.text = row.label;
        item.setOrnament(
          row.active ? PopupMenu.Ornament.CHECK : PopupMenu.Ornament.NONE,
        );
        item.setSensitive(row.sensitive);
      }
    }
    this.refreshItem?.setSensitive(state.refreshSensitive);
  }

  private rebuild(state: ModelMenuState): void {
    const menu = this.modelMenu.menu;
    menu.removeAll();
    this.items = new Map();
    this.refreshItem = null;
    if (state.rows.length === 0) {
      return;
    }

    if (state.notice) {
      const notice = new PopupMenu.PopupMenuItem(state.notice);
      notice.setSensitive(false);
      menu.addMenuItem(notice);
    }
    for (const row of state.rows) {
      const item = new PopupMenu.PopupImageMenuItem(
        row.label,
        modelGIcon(this.extensionPath(), row.iconName),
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
    for (const removal of state.removals) {
      const item = new PopupMenu.PopupImageMenuItem(
        removal.label,
        "user-trash-symbolic",
      );
      item.connect("activate", () => this.actions.remove(removal.id));
      menu.addMenuItem(item);
    }
    this.refreshItem = new PopupMenu.PopupImageMenuItem(
      "Refresh Models",
      "view-refresh-symbolic",
    );
    this.refreshItem.connect("activate", () => this.actions.refresh());
    menu.addMenuItem(this.refreshItem);
  }
}

/**
 * Creates the controller of `modelMenu`, which draws the submenu with a
 * {@link GnomeModelMenuView}, handles its items, and reports job results as
 * GNOME Shell notifications.
 */
export function createModelMenuController(
  modelMenu: PopupMenu.PopupSubMenuMenuItem,
  extensionPath: () => string,
  services: Omit<ModelMenuHost, "startedJobs" | "notify">,
): ModelMenuController {
  const actions: ModelMenuActions = {
    select: (id) => controller.select(id),
    cancel: (jobId) => controller.cancel(jobId),
    remove: (id) => controller.remove(id),
    refresh: () => controller.refresh(),
  };
  const controller = new ModelMenuController(
    new GnomeModelMenuView(modelMenu, extensionPath, actions),
    {
      ...services,
      startedJobs,
      notify: (body) => Main.notify(NOTIFICATION_TITLE, body),
    },
  );
  return controller;
}
