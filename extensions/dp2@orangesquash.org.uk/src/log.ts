// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Logs `err` to the journal after `message`. GJS's `logError` throws unless
 * its first argument is an object, and a promise can be rejected with any
 * value, so any other value is logged as an `Error` with its string form.
 */
export function logFailure(err: unknown, message: string): void {
  const exception =
    typeof err === "object" && err !== null ? err : new Error(String(err));
  logError(exception, message);
}
