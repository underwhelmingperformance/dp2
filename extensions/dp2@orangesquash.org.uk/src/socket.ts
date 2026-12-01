// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

import type { VarlinkConnection } from "./channel.js";
import { INTERFACE_NAME } from "./protocol.js";

function connectAsync(
  socketPath: string,
  cancellable: Gio.Cancellable | null,
): Promise<Gio.SocketConnection> {
  const client = new Gio.SocketClient();
  const address = Gio.UnixSocketAddress.new(socketPath);
  return new Promise<Gio.SocketConnection>((resolve, reject) => {
    client.connect_async(address, cancellable, (_src, res) => {
      try {
        resolve(client.connect_finish(res));
      } catch (err) {
        reject(err);
      }
    });
  });
}

function writeAllBytes(
  outStream: Gio.OutputStream,
  bytes: GLib.Bytes,
  cancellable: Gio.Cancellable | null,
): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    outStream.write_bytes_async(
      bytes,
      GLib.PRIORITY_DEFAULT,
      cancellable,
      (_src, res) => {
        try {
          outStream.write_bytes_finish(res);
          resolve();
        } catch (err) {
          reject(err);
        }
      },
    );
  });
}

function readUntilNul(
  dataIn: Gio.DataInputStream,
  cancellable: Gio.Cancellable | null,
): Promise<string | Uint8Array | null> {
  return new Promise<string | Uint8Array | null>((resolve, reject) => {
    dataIn.read_upto_async(
      "\0",
      1,
      GLib.PRIORITY_DEFAULT,
      cancellable,
      (_src, res) => {
        try {
          const [line] = dataIn.read_upto_finish(res);
          // GJS returns null for an empty message too. Its terminator is
          // still buffered.
          if (line === null && dataIn.get_available() === 0) {
            resolve(null);
            return;
          }
          // read_upto leaves the NUL terminator in the stream. It is already
          // buffered, so this read does not block.
          dataIn.read_byte(cancellable);
          resolve(line ?? "");
        } catch (err) {
          reject(err);
        }
      },
    );
  });
}

/**
 * Connects to the Varlink service on the Unix socket at `socketPath`.
 */
export async function connectUnixSocket(
  socketPath: string,
  cancellable: Gio.Cancellable | null,
): Promise<VarlinkConnection> {
  const connection = await connectAsync(socketPath, cancellable);
  const dataIn = new Gio.DataInputStream({
    base_stream: connection.get_input_stream(),
  });
  return {
    send: (bytes) =>
      writeAllBytes(connection.get_output_stream(), bytes, cancellable),
    receive: () => readUntilNul(dataIn, cancellable),
    close: () => {
      try {
        connection.close(null);
      } catch {
        // Connection already closed.
      }
    },
  };
}

/**
 * Returns the path of the daemon's Varlink socket: `DP2_VARLINK_SOCKET` when
 * it is set, otherwise the interface's name in the user's runtime directory.
 */
export function resolveSocketPath(): string {
  const explicit = GLib.getenv("DP2_VARLINK_SOCKET");
  if (explicit !== null && explicit.length > 0) {
    return explicit;
  }
  return GLib.build_filenamev([GLib.get_user_runtime_dir(), INTERFACE_NAME]);
}
