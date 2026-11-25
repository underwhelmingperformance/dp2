// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import { describeError } from "./format.js";

/**
 * Builds rejection handlers for the indicator's calls. Failures caused by
 * cancelling outstanding calls, when the indicator is destroyed, are ignored.
 */
export class Failures {
  private readonly cancellable: Gio.Cancellable;
  private readonly notify: (body: string) => void;

  constructor(cancellable: Gio.Cancellable, notify: (body: string) => void) {
    this.cancellable = cancellable;
    this.notify = notify;
  }

  /**
   * Returns a handler that logs and notifies a failure to do `action`, for a
   * request that the user made.
   */
  reported(action: string): (err: unknown) => void {
    return (err: unknown) => {
      if (this.cancellable.is_cancelled()) {
        return;
      }
      logError(err, `dp2 could not ${action}`);
      this.notify(`Could not ${action}: ${describeError(err)}`);
    };
  }

  /** Returns a handler that logs a failure to do `action`. */
  logged(action: string): (err: unknown) => void {
    return (err: unknown) => {
      if (this.cancellable.is_cancelled()) {
        return;
      }
      logError(err, `dp2 could not ${action}`);
    };
  }
}
