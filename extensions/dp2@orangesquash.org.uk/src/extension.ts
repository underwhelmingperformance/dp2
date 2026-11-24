// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { Extension } from "resource:///org/gnome/shell/extensions/extension.js";
import * as Main from "resource:///org/gnome/shell/ui/main.js";

import { Dp2Indicator } from "./indicator.js";

/**
 * GNOME Shell extension entry point for the Depth Pro 2 virtual camera.
 */
export default class Dp2Extension extends Extension {
  private indicator: InstanceType<typeof Dp2Indicator> | null = null;

  override enable(): void {
    this.indicator = new Dp2Indicator();
    this.indicator.setExtensionPath(this.path);
    Main.panel.addToStatusArea("dp2-camera", this.indicator);
  }

  override disable(): void {
    if (this.indicator) {
      this.indicator.destroy();
      this.indicator = null;
    }
  }
}
