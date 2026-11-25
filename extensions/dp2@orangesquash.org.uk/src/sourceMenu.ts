// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { chooseVideoWithZenity, populateSourceMenu } from "./menus.js";
import type { SourceDeviceInfo, StatusSnapshot } from "./types.js";

/** What the user can do in the Input Source submenu. */
export interface SourceMenuActions {
  select(name: string): Promise<void>;
  importVideo(path: string): Promise<void>;
  /** Returns a handler that reports a failure to do `action`. */
  onFailure(action: string): (err: unknown) => void;
}

/** Keeps the Input Source submenu in step with the daemon. */
export class SourceMenuController {
  private readonly sourceMenu: PopupMenu.PopupSubMenuMenuItem;
  private readonly actions: SourceMenuActions;
  /** The sources of the last snapshot, which the preview caption names. */
  sources: SourceDeviceInfo[];

  constructor(
    sourceMenu: PopupMenu.PopupSubMenuMenuItem,
    actions: SourceMenuActions,
  ) {
    this.sourceMenu = sourceMenu;
    this.actions = actions;
    this.sources = [];
  }

  /** Draws the submenu for a snapshot of the daemon. */
  show(status: StatusSnapshot, sources: SourceDeviceInfo[]): void {
    this.sources = sources;
    populateSourceMenu(
      this.sourceMenu,
      sources,
      status.source_name ?? null,
      (name) =>
        void this.actions
          .select(name)
          .catch(this.actions.onFailure("switch the source")),
      () =>
        void this.chooseVideo().catch(
          this.actions.onFailure("import the video"),
        ),
    );
  }

  private async chooseVideo(): Promise<void> {
    const selected = await chooseVideoWithZenity();
    if (selected.length > 0) {
      await this.actions.importVideo(selected);
    }
  }
}
