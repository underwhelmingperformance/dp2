// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GLib from "gi://GLib";

export const INTERFACE_NAME = "uk.org.orangesquash.dp2";

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8");

interface VarlinkWireReply<T> {
  error?: string;
  parameters?: T;
  continues?: boolean;
}

/**
 * An error reply from the daemon. The message contains the error name and the
 * error's `message` parameter, or its other parameters when it has none.
 */
export class VarlinkReplyError extends Error {
  /** The fully qualified error name. */
  readonly error: string;
  readonly parameters: Record<string, unknown>;

  constructor(error: string, parameters: Record<string, unknown>) {
    const detail =
      typeof parameters["message"] === "string"
        ? parameters["message"]
        : Object.entries(parameters)
            .map(([key, value]) => `${key}=${String(value)}`)
            .join(", ");
    super(detail ? `${error}: ${detail}` : error);
    this.error = error;
    this.parameters = parameters;
  }

  /** The error name without its interface, for example `ModelRequired`. */
  get shortName(): string {
    return this.error.slice(this.error.lastIndexOf(".") + 1);
  }
}

/** A decoded successful reply and whether the daemon will send more. */
export interface DecodedReply<T> {
  parameters: T;
  continues: boolean;
}

/**
 * Encodes a call to `method` on the dp2 interface as a NUL-terminated
 * Varlink message, setting the `more` flag when `more` is true.
 */
export function encodeCall(
  method: string,
  parameters: Record<string, unknown>,
  more: boolean,
): GLib.Bytes {
  const call = {
    method: `${INTERFACE_NAME}.${method}`,
    parameters,
    ...(more ? { more: true } : {}),
  };
  return GLib.Bytes.new(TEXT_ENCODER.encode(`${JSON.stringify(call)}\0`));
}

/**
 * Decodes one Varlink reply message read up to its NUL terminator. For an
 * error reply, throws a {@link VarlinkReplyError}.
 */
export function decodeReply<T>(
  method: string,
  raw: string | Uint8Array | null,
): DecodedReply<T> {
  if (!raw || (typeof raw !== "string" && raw.length === 0)) {
    throw new Error(`Empty Varlink reply for ${method}`);
  }

  const decoded = typeof raw === "string" ? raw : TEXT_DECODER.decode(raw);
  const parsed = JSON.parse(decoded) as VarlinkWireReply<T>;
  if (parsed.error) {
    throw new VarlinkReplyError(
      parsed.error,
      (parsed.parameters ?? {}) as Record<string, unknown>,
    );
  }

  return {
    parameters: (parsed.parameters ?? {}) as T,
    continues: parsed.continues === true,
  };
}
