// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { formatPreviewCaption } from "./format.js";
import type { PreviewMenuItem } from "./preview.js";
import type {
  PreviewFrameInfo,
  SourceDeviceInfo,
  StatusSnapshot,
} from "./types.js";

/**
 * Shows what the camera is doing: the preview image with its caption, and
 * the camera switch.
 */
export class CameraView {
  private readonly previewItem: InstanceType<typeof PreviewMenuItem>;
  private readonly cameraSwitch: PopupMenu.PopupSwitchMenuItem;
  /** The sequence number of the frame shown, or -1 when none is shown. */
  shownSequence: number;

  constructor(
    previewItem: InstanceType<typeof PreviewMenuItem>,
    cameraSwitch: PopupMenu.PopupSwitchMenuItem,
  ) {
    this.previewItem = previewItem;
    this.cameraSwitch = cameraSwitch;
    this.shownSequence = -1;
  }

  /** Shows the camera state and the caption of `status`. */
  showStatus(
    status: StatusSnapshot,
    sources: readonly SourceDeviceInfo[],
  ): void {
    const stopped = status.state === "stopped";
    this.cameraSwitch.setToggleState(!stopped);
    if (stopped) {
      this.showPlaceholder("Camera stopped");
    }
    this.previewItem.setCaption(formatPreviewCaption(status, sources));
  }

  /** Shows `frame` unless it is the frame already shown. */
  showFrame(frame: PreviewFrameInfo | null): void {
    if (frame && frame.sequence !== this.shownSequence) {
      this.shownSequence = frame.sequence;
      this.previewItem.updateFrame(frame);
    }
  }

  /**
   * Shows that the daemon is not running. Turning the camera on starts it
   * through socket activation.
   */
  showNotRunning(): void {
    this.cameraSwitch.setToggleState(false);
    this.showPlaceholder("Camera stopped");
    this.previewItem.setCaption("dp2 is not running");
  }

  /** Shows that the daemon could not be reached, and why. */
  showUnavailable(err: unknown): void {
    this.showPlaceholder("dp2 service unavailable");
    this.previewItem.setCaption(
      err instanceof Error ? err.message : String(err),
    );
  }

  private showPlaceholder(message: string): void {
    this.shownSequence = -1;
    this.previewItem.showPlaceholder(message);
  }
}
