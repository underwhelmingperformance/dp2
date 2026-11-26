// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GObject from "gi://GObject";
import St from "gi://St";

import * as QuickSettings from "resource:///org/gnome/shell/ui/quickSettings.js";

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";

import { ICON } from "./icon.js";
import type { IndicatorView } from "./views.js";

/**
 * The top-bar indicator. It shows the camera icon while the camera publishes
 * video, a ring with the progress of a model download, and a badge after a
 * download fails until the user opens the menu.
 */
export const DepthCameraIndicator = GObject.registerClass(
  class DepthCameraIndicator extends QuickSettings.SystemIndicator {
    private camera!: St.Icon;
    private ring!: St.DrawingArea;
    private badge!: St.Icon;
    private fraction!: number | null;

    override _init(): void {
      super._init();
      this.fraction = null;
      this.camera = this._addIndicator();
      this.camera.icon_name = ICON;
      this.camera.accessible_name = _("Depth Camera is on");
      this.ring = new St.DrawingArea({
        style_class: "dp2-download-ring",
        accessible_name: _("Downloading a model"),
      });
      this.ring.connect("repaint", (area) => this.paintRing(area));
      this.add_child(this.ring);
      this.badge = this._addIndicator();
      this.badge.icon_name = "dialog-warning-symbolic";
      this.badge.accessible_name = _("A model download failed");
      this.render({
        visible: false,
        streaming: false,
        download: null,
        failed: false,
      });
    }

    render(view: IndicatorView): void {
      this.visible = view.visible;
      this.camera.visible = view.streaming || view.download === null;
      this.ring.visible = view.download !== null;
      this.badge.visible = view.failed;
      this.fraction = view.download?.fraction ?? null;
      this.ring.queue_repaint();
    }

    /** Draws a faint full circle and, over it, the download's progress. */
    private paintRing(area: St.DrawingArea): void {
      const cr = area.get_context();
      const [width, height] = area.get_surface_size();
      const { red, green, blue, alpha } = area
        .get_theme_node()
        .get_foreground_color();
      const radius = Math.min(width, height) / 2 - 2;
      const start = -Math.PI / 2;
      cr.setLineWidth(2);
      cr.setSourceRGBA(red / 255, green / 255, blue / 255, (alpha / 255) * 0.3);
      cr.arc(width / 2, height / 2, radius, 0, 2 * Math.PI);
      cr.stroke();
      // An unknown size draws a quarter, so the ring still shows activity.
      const share = this.fraction ?? 0.25;
      cr.setSourceRGBA(red / 255, green / 255, blue / 255, alpha / 255);
      cr.arc(width / 2, height / 2, radius, start, start + share * 2 * Math.PI);
      cr.stroke();
      cr.$dispose();
    }
  },
);
