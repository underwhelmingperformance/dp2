// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GLib from "gi://GLib";

export const INTERFACE_NAME = "uk.org.orangesquash.dp2";

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8");

interface VarlinkErrorPayload {
  message?: string;
  id?: string | number;
}

interface VarlinkWireReply<T> {
  error?: string;
  parameters?: T & VarlinkErrorPayload;
  continues?: boolean;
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
 * error reply, throws an Error containing the Varlink error name and message.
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
    const detail =
      parsed.parameters?.message ?? parsed.parameters?.id ?? parsed.error;
    throw new Error(`${parsed.error}: ${String(detail)}`);
  }

  return {
    parameters: (parsed.parameters ?? {}) as T,
    continues: parsed.continues === true,
  };
}
