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
  private readonly toggledHandler: number;
  /** The sequence number of the frame shown, or -1 when none is shown. */
  shownSequence: number;

  /** `onToggled` runs when the user turns the camera switch on or off. */
  constructor(
    previewItem: InstanceType<typeof PreviewMenuItem>,
    cameraSwitch: PopupMenu.PopupSwitchMenuItem,
    onToggled: (on: boolean) => void,
  ) {
    this.previewItem = previewItem;
    this.cameraSwitch = cameraSwitch;
    this.toggledHandler = cameraSwitch.connect("toggled", (_item, on) =>
      onToggled(on),
    );
    this.shownSequence = -1;
  }

  /**
   * Moves the camera switch to `on` without running the toggle handler. From
   * GNOME Shell 51, `setToggleState` emits `toggled`, which would otherwise
   * send the state that the daemon reported back to the daemon.
   */
  private showSwitch(on: boolean): void {
    this.cameraSwitch.block_signal_handler(this.toggledHandler);
    this.cameraSwitch.setToggleState(on);
    this.cameraSwitch.unblock_signal_handler(this.toggledHandler);
  }

  /** Shows the camera state and the caption of `status`. */
  showStatus(
    status: StatusSnapshot,
    sources: readonly SourceDeviceInfo[],
  ): void {
    const stopped = status.state === "stopped" || status.state === "exited";
    this.showSwitch(!stopped);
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
    this.showSwitch(false);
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
