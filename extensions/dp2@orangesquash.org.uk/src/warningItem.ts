// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Clutter from "gi://Clutter";
import GObject from "gi://GObject";
import St from "gi://St";

import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import type { PerformanceAction, PerformanceWarning } from "./performance.js";
import { warningActionText, warningBody, warningTitle } from "./text.js";

/** The performance warning under the preview. */
export const WarningItem = GObject.registerClass(
  class WarningItem extends PopupMenu.PopupBaseMenuItem {
    private title!: St.Label;
    private body!: St.Label;
    private actionBox!: St.BoxLayout;
    private onAction!: (action: PerformanceAction) => void;

    override _init(): void {
      super._init({
        reactive: false,
        can_focus: false,
        style_class: "dp2-warning-item",
      });
      this.onAction = () => {};
      const box = new St.BoxLayout({
        orientation: Clutter.Orientation.VERTICAL,
        x_expand: true,
        style_class: "dp2-warning-box",
      });
      this.title = new St.Label({ style_class: "dp2-warning-title" });
      this.body = new St.Label({ style_class: "dp2-warning-body" });
      this.body.clutter_text.line_wrap = true;
      this.actionBox = new St.BoxLayout({ style_class: "dp2-warning-actions" });
      box.add_child(this.title);
      box.add_child(this.body);
      box.add_child(this.actionBox);
      this.add_child(box);
    }

    setHandler(onAction: (action: PerformanceAction) => void): void {
      this.onAction = onAction;
    }

    render(warning: PerformanceWarning | null): void {
      this.visible = warning !== null;
      if (warning === null) {
        return;
      }
      this.title.text = warningTitle(warning);
      this.body.text = warningBody(warning);
      this.actionBox.destroy_all_children();
      for (const action of warning.actions) {
        const button = new St.Button({
          label: warningActionText(action),
          style_class: "button dp2-warning-action",
        });
        button.connect("clicked", () => this.onAction(action));
        this.actionBox.add_child(button);
      }
    }
  },
);
