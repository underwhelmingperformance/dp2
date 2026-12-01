// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { Extension } from "resource:///org/gnome/shell/extensions/extension.js";

import { DepthCamera } from "./depthCamera.js";

/** GNOME Shell extension entry point for the dp2 depth camera. */
export default class Dp2Extension extends Extension {
  private camera: DepthCamera | null = null;

  override enable(): void {
    this.initTranslations();
    this.camera = new DepthCamera(this.path);
  }

  override disable(): void {
    this.camera?.destroy();
    this.camera = null;
  }
}
