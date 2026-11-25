// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Clutter from "gi://Clutter";
import GObject from "gi://GObject";
import St from "gi://St";

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import type { ModelId } from "./generated/wire.js";
import { setupButtonText } from "./text.js";
import type { MenuBody } from "./views.js";

/** The guided setup, shown while no model is downloaded. */
export const SetupItem = GObject.registerClass(
  class SetupItem extends PopupMenu.PopupBaseMenuItem {
    chooser!: St.Button;
    private download!: St.Button;
    private onDownload!: () => void;

    override _init(): void {
      super._init({
        reactive: false,
        can_focus: false,
        style_class: "dp2-setup-item",
      });
      this.onDownload = () => {};
      const box = new St.BoxLayout({
        orientation: Clutter.Orientation.VERTICAL,
        x_expand: true,
        style_class: "dp2-setup-box",
      });
      box.add_child(
        new St.Label({
          text: _("Set Up Depth Effects"),
          style_class: "dp2-setup-title",
        }),
      );
      const body = new St.Label({
        text: _(
          "Effects such as Background Blur estimate depth with a model that runs on this computer. Choose one to download.",
        ),
        style_class: "dp2-setup-body",
      });
      body.clutter_text.line_wrap = true;
      box.add_child(body);
      const buttons = new St.BoxLayout({ style_class: "dp2-setup-actions" });
      this.download = new St.Button({
        style_class: "button default dp2-setup-download",
      });
      this.download.connect("clicked", () => this.onDownload());
      this.chooser = new St.Button({
        label: _("Choose a Model"),
        style_class: "button",
      });
      buttons.add_child(this.download);
      buttons.add_child(this.chooser);
      box.add_child(buttons);
      this.add_child(box);
    }

    render(
      view: Extract<MenuBody, { kind: "setup" }>,
      download: (model: ModelId) => void,
    ): void {
      const state = view.download;
      this.download.label =
        state.kind === "downloading" && state.fraction !== null
          ? `${setupButtonText(state)} ${Math.round(state.fraction * 100)}%`
          : setupButtonText(state);
      this.download.reactive =
        state.kind === "ready" || state.kind === "failed";
      this.onDownload = () => {
        if (state.kind === "ready" || state.kind === "failed") {
          download(state.model);
        }
      };
    }
  },
);
