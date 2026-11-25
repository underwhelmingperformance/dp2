// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { decodeError, type KnownError } from "./generated/wire.js";
import { INTERFACE_NAME } from "./protocol.js";

/**
 * An error reply from the daemon. An error from another interface, or one
 * that this version of the extension does not know, is `Unknown`.
 */
export type Dp2Error = KnownError | { name: "Unknown"; error: string };

/** Decodes the error reply named `error` with `parameters`. */
export function dp2ErrorFrom(error: string, parameters: unknown): Dp2Error {
  const prefix = `${INTERFACE_NAME}.`;
  const known = error.startsWith(prefix)
    ? decodeError(error.slice(prefix.length), parameters, error)
    : null;
  return known ?? { name: "Unknown", error };
}

/** The daemon refused a request. `reason` says why. */
export class Dp2RequestError extends Error {
  readonly method: string;
  readonly reason: Dp2Error;

  constructor(method: string, reason: Dp2Error) {
    super(`dp2 refused ${method}: ${reason.name}`);
    this.method = method;
    this.reason = reason;
  }
}
