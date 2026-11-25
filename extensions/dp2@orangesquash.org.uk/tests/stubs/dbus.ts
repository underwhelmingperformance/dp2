// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/** Answers a session bus call to `method`, or rejects with its error. */
type SessionCall = (method: string) => Promise<unknown>;

let answer: SessionCall = () => Promise.resolve(null);

/** Makes `call` answer every later session bus call. */
export function answerSessionCalls(call: SessionCall): void {
  answer = call;
}

/** The outcome of a session bus call, which `call_finish` returns or throws. */
type CallResult = { ok: true; reply: unknown } | { ok: false; error: unknown };

/** Stand-in for the session bus connection, `Gio.DBus.session`. */
export class DBusConnection {
  call(
    _busName: string,
    _objectPath: string,
    _interfaceName: string,
    methodName: string,
    _parameters: unknown,
    _replyType: unknown,
    _flags: number,
    _timeoutMsec: number,
    _cancellable: unknown,
    callback: (conn: DBusConnection, res: CallResult) => void,
  ): void {
    answer(methodName).then(
      (reply) => callback(this, { ok: true, reply }),
      (error: unknown) => callback(this, { ok: false, error }),
    );
  }

  call_finish(res: CallResult): unknown {
    if (!res.ok) {
      throw res.error;
    }
    return res.reply;
  }
}
