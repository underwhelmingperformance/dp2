// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import type { VarlinkChannel } from "./channel.js";
import { Dp2RequestError, dp2ErrorFrom } from "./dp2Error.js";
import { VarlinkReplyError } from "./protocol.js";
import {
  type Dp2Methods,
  METHODS,
  type MethodName,
  type Replies,
} from "./generated/wire.js";

/**
 * Calls the daemon's methods with typed parameters, and decodes every reply
 * with the method's schema. An error reply rejects with a
 * {@link Dp2RequestError}, and a reply of the wrong shape with a
 * `ReplyShapeError`.
 */
export class Dp2Client {
  private readonly channel: VarlinkChannel;

  constructor(channel: VarlinkChannel) {
    this.channel = channel;
  }

  /**
   * Calls `method` and resolves with its single reply. `replyTimeoutMs` of
   * null waits for the reply without a deadline, for a method that replies
   * after a long operation.
   */
  call<M extends MethodName>(
    method: M,
    parameters: Dp2Methods[M],
    cancellable: Gio.Cancellable | null,
    replyTimeoutMs?: number | null,
  ): Promise<Replies[M]> {
    return this.exchange(
      method,
      parameters,
      false,
      () => {},
      cancellable,
      replyTimeoutMs,
    );
  }

  /**
   * Calls `method` with `more`, passes each reply to `onReply`, and resolves
   * with the last reply once the daemon ends the stream.
   */
  follow<M extends MethodName>(
    method: M,
    parameters: Dp2Methods[M],
    onReply: (reply: Replies[M]) => void,
    cancellable: Gio.Cancellable | null,
  ): Promise<Replies[M]> {
    return this.exchange(method, parameters, true, onReply, cancellable);
  }

  private async exchange<M extends MethodName>(
    method: M,
    parameters: Dp2Methods[M],
    more: boolean,
    onReply: (reply: Replies[M]) => void,
    cancellable: Gio.Cancellable | null,
    replyTimeoutMs?: number | null,
  ): Promise<Replies[M]> {
    const schema = METHODS[method];
    let last: Replies[M] | null = null;
    try {
      await this.channel.exchange<object>(
        method,
        { ...parameters },
        more,
        (raw) => {
          last = schema.decode(raw, method);
          onReply(last);
        },
        cancellable,
        replyTimeoutMs,
      );
    } catch (err) {
      if (err instanceof VarlinkReplyError) {
        throw new Dp2RequestError(
          method,
          dp2ErrorFrom(err.error, err.parameters),
        );
      }
      throw err;
    }
    if (last === null) {
      throw new Error(`dp2 sent no reply to ${method}`);
    }
    return last;
  }
}
