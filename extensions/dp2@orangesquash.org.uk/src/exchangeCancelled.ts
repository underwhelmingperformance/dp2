// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/** The caller cancelled an exchange before the daemon ended it. */
export class ExchangeCancelledError extends Error {
  readonly method: string;

  constructor(method: string) {
    super(`the ${method} call was cancelled`);
    this.method = method;
  }
}
