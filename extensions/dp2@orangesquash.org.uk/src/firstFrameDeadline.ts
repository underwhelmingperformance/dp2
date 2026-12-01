// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GLib from "gi://GLib";

const FRAME_TIMEOUT_MS = 3000;

export interface FirstFrameDeadline {
  /** Records a delivered frame. */
  frameArrived(): void;
  /** Removes the pending deadline without reporting a failure. */
  cancel(): void;
}

/**
 * Calls `failed` if no frame arrives within three seconds of opening a native
 * preview stream. Once a frame has arrived, a pause in delivery is not a
 * failure: the byte preview would stall in the same way while the daemon
 * produces no frames, for example while it loads a model. A stream that
 * breaks later reports it through its own failure signal.
 */
export function firstFrameDeadline(
  failed: (message: string) => void,
): FirstFrameDeadline {
  let timeout: number | null = GLib.timeout_add(
    GLib.PRIORITY_DEFAULT,
    FRAME_TIMEOUT_MS,
    () => {
      timeout = null;
      failed("the PipeWire stream did not deliver a frame");
      return GLib.SOURCE_REMOVE;
    },
  );
  const cancel = () => {
    if (timeout !== null) {
      GLib.source_remove(timeout);
      timeout = null;
    }
  };
  return { frameArrived: cancel, cancel };
}
