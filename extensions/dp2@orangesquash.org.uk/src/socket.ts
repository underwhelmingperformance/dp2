// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

export function connectUnix(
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

export function writeAllBytes(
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

export function readUntilNul(
  dataIn: Gio.DataInputStream,
  cancellable: Gio.Cancellable | null,
): Promise<string | Uint8Array> {
  return new Promise<string | Uint8Array>((resolve, reject) => {
    dataIn.read_upto_async(
      "\0",
      1,
      GLib.PRIORITY_DEFAULT,
      cancellable,
      (_src, res) => {
        try {
          const [line] = dataIn.read_upto_finish(res);
          resolve(line ?? "");
        } catch (err) {
          reject(err);
        }
      },
    );
  });
}
