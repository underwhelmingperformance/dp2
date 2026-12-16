// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type GLib from "gi://GLib";

import type { VarlinkConnection } from "../src/channel.js";

/** Decodes the bytes that the extension sent as UTF-8 text. */
export function sentText(bytes: GLib.Bytes): string {
  return new TextDecoder().decode(bytes.get_data() ?? new Uint8Array());
}

/** A Varlink reply as the daemon sends it. */
export interface WireReply {
  parameters?: Record<string, unknown>;
  continues?: boolean;
  error?: string;
}

/**
 * A connection that answers with scripted replies. Once the script runs
 * out, `receive` waits until the connection is closed and then rejects, as
 * a socket read does.
 */
export class FakeConnection implements VarlinkConnection {
  readonly sent: unknown[];
  closed: boolean;
  private readonly replies: WireReply[];
  private waiting: ((err: Error) => void) | null;

  constructor(replies: WireReply[]) {
    this.sent = [];
    this.closed = false;
    this.replies = [...replies];
    this.waiting = null;
  }

  send(bytes: GLib.Bytes): Promise<void> {
    this.sent.push(JSON.parse(sentText(bytes).replace(/\0$/u, "")));
    return Promise.resolve();
  }

  receive(): Promise<string> {
    const next = this.replies.shift();
    if (next) {
      return Promise.resolve(JSON.stringify(next));
    }
    return new Promise((_resolve, reject) => {
      this.waiting = reject;
    });
  }

  close(): void {
    this.closed = true;
    this.waiting?.(new Error("connection closed"));
    this.waiting = null;
  }
}

/** Lets the promise callbacks queued by finished calls run. */
export async function flushMicrotasks(): Promise<void> {
  for (let turn = 0; turn < 20; turn += 1) {
    await Promise.resolve();
  }
}
