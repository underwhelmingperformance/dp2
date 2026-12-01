// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";
import GLib from "gi://GLib";

import { ExchangeCancelledError } from "./exchangeCancelled.js";
import { decodeReply, encodeCall } from "./protocol.js";

/** One connection to the Varlink service. */
export interface VarlinkConnection {
  send(bytes: GLib.Bytes): Promise<void>;
  /** Reads a NUL-terminated message, or returns null at EOF between messages. */
  receive(): Promise<string | Uint8Array | null>;
  close(): void;
}

/** Opens a connection to the Varlink service at a socket path. */
export type VarlinkConnector = (
  socketPath: string,
  cancellable: Gio.Cancellable | null,
) => Promise<VarlinkConnection>;

/**
 * How long a call waits for its first reply. A daemon that accepts a
 * connection and never replies would otherwise leave the call pending until
 * the connection closes.
 */
export const REPLY_TIMEOUT_MS = 10_000;

/**
 * Makes Varlink calls to the dp2 interface, one connection per call.
 */
export class VarlinkChannel {
  readonly socketPath: string;
  private readonly connect: VarlinkConnector;
  private readonly replyTimeoutMs: number;

  constructor(
    socketPath: string,
    connect: VarlinkConnector,
    replyTimeoutMs: number,
  ) {
    this.socketPath = socketPath;
    this.connect = connect;
    this.replyTimeoutMs = replyTimeoutMs;
  }

  /**
   * Sends one method call and passes each reply to `onReply`. Without `more`
   * the daemon sends a single reply. With `more` it keeps sending replies
   * until one has `continues` unset or false, or closes the connection
   * between replies. Resolves with the last reply.
   *
   * Only the first reply has a deadline, because the daemon sends later
   * replies when a job changes, and a model load can take longer than any
   * fixed deadline. `replyTimeoutMs` of null removes the first deadline too,
   * for a call that the daemon answers only after a long operation.
   */
  async exchange<T extends object>(
    method: string,
    parameters: Record<string, unknown>,
    more: boolean,
    onReply: (reply: T) => void,
    cancellable: Gio.Cancellable | null,
    replyTimeoutMs: number | null = this.replyTimeoutMs,
  ): Promise<T> {
    const connection = await this.connect(this.socketPath, cancellable);

    try {
      await connection.send(encodeCall(method, parameters, more));
      let raw =
        replyTimeoutMs === null
          ? await connection.receive()
          : await this.firstReply(method, connection, replyTimeoutMs);
      for (;;) {
        // A read can complete from buffered data after the cancellable is
        // cancelled, so the reply would still reach a caller that has gone.
        if (cancellable?.is_cancelled() === true) {
          throw new ExchangeCancelledError(method);
        }
        const reply = decodeReply<T>(method, raw);
        onReply(reply.parameters);
        if (!more || !reply.continues) {
          return reply.parameters;
        }
        raw = await connection.receive();
        if (raw === null) {
          return reply.parameters;
        }
      }
    } finally {
      connection.close();
    }
  }

  /**
   * Sends one method call and resolves with its single reply. See
   * {@link VarlinkChannel.exchange} for `replyTimeoutMs`.
   */
  call<T extends object>(
    method: string,
    parameters: Record<string, unknown> = {},
    cancellable: Gio.Cancellable | null = null,
    replyTimeoutMs: number | null = this.replyTimeoutMs,
  ): Promise<T> {
    return this.exchange<T>(
      method,
      parameters,
      false,
      () => {},
      cancellable,
      replyTimeoutMs,
    );
  }

  /**
   * Waits for the first reply on `connection`, closing the connection and
   * rejecting if none arrives within the reply timeout.
   */
  private firstReply(
    method: string,
    connection: VarlinkConnection,
    timeoutMs: number,
  ): Promise<string | Uint8Array | null> {
    return new Promise((resolve, reject) => {
      let timedOut = false;
      const timer = GLib.timeout_add(GLib.PRIORITY_DEFAULT, timeoutMs, () => {
        timedOut = true;
        connection.close();
        reject(
          new Error(
            `dp2 did not reply to ${method} within ${timeoutMs / 1000} s`,
          ),
        );
        return GLib.SOURCE_REMOVE;
      });
      connection.receive().then(
        (raw) => {
          if (!timedOut) {
            GLib.source_remove(timer);
            resolve(raw);
          }
        },
        (err: unknown) => {
          if (!timedOut) {
            GLib.source_remove(timer);
            reject(err);
          }
        },
      );
    });
  }
}
