// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Stand-in for the parts of `gi://Gio` that the tested modules use at run
 * time. The Unix socket connector is replaced in the tests, so only
 * `Cancellable` is needed.
 */
export class Cancellable {
  private cancelled = false;

  cancel(): void {
    this.cancelled = true;
  }

  is_cancelled(): boolean {
    return this.cancelled;
  }
}

export default { Cancellable };
