// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

import type {
  DaemonSnapshot,
  EffectInfo,
  EffectSettings,
  ModelInfo,
  PreviewFrameInfo,
  SourceDeviceInfo,
  SourceReply,
  StatusSnapshot,
} from "./types.js";

export const INTERFACE_NAME = "uk.org.orangesquash.dp2";

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8");

interface VarlinkErrorPayload {
  message?: string;
  id?: string;
}

interface VarlinkWireReply<T> {
  error?: string;
  parameters?: T & VarlinkErrorPayload;
}

/**
 * Resolves the Unix socket path for the dp2 Varlink service.
 */
export function resolveSocketPath(): string {
  const explicit = GLib.getenv("DP2_VARLINK_SOCKET");
  if (explicit && explicit.length > 0) {
    return explicit;
  }

  const runtimeDir = GLib.get_user_runtime_dir();
  return GLib.build_filenamev([runtimeDir, INTERFACE_NAME]);
}

function connectUnix(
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

/**
 * Pure GJS Varlink-over-Unix-socket client for uk.org.orangesquash.dp2.
 */
export class Dp2VarlinkClient {
  private readonly path: string;

  constructor(socketPath: string = resolveSocketPath()) {
    this.path = socketPath;
  }

  get socketPath(): string {
    return this.path;
  }

  async call<T extends object>(
    method: string,
    parameters: Record<string, unknown> = {},
    cancellable: Gio.Cancellable | null = null,
  ): Promise<T> {
    const connection = await connectUnix(this.path, cancellable);

    try {
      const payload = `${JSON.stringify({
        method: `${INTERFACE_NAME}.${method}`,
        parameters,
      })}\0`;
      const bytes = GLib.Bytes.new(TEXT_ENCODER.encode(payload));
      await writeAllBytes(connection.get_output_stream(), bytes, cancellable);

      const dataIn = new Gio.DataInputStream({
        base_stream: connection.get_input_stream(),
      });
      const rawReply = await readUntilNul(dataIn, cancellable);

      if (
        !rawReply ||
        (typeof rawReply !== "string" && rawReply.length === 0)
      ) {
        throw new Error(`Empty Varlink reply for ${method}`);
      }

      const decoded =
        typeof rawReply === "string" ? rawReply : TEXT_DECODER.decode(rawReply);
      const parsed = JSON.parse(decoded) as VarlinkWireReply<T>;

      if (parsed.error) {
        const detail =
          parsed.parameters?.message ?? parsed.parameters?.id ?? parsed.error;
        throw new Error(`${parsed.error}: ${detail}`);
      }

      return (parsed.parameters ?? {}) as T;
    } finally {
      try {
        connection.close(null);
      } catch {
        // Connection already closed.
      }
    }
  }

  async getStatus(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<StatusSnapshot> {
    const reply = await this.call<{ status: StatusSnapshot }>(
      "GetStatus",
      {},
      cancellable,
    );
    return reply.status;
  }

  async listEffects(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<EffectInfo[]> {
    const reply = await this.call<{ effects?: EffectInfo[] }>(
      "ListEffects",
      {},
      cancellable,
    );
    return reply.effects ?? [];
  }

  async setEffect(
    effect: EffectSettings,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<EffectSettings> {
    const reply = await this.call<{ effect: EffectSettings }>(
      "SetEffect",
      { effect },
      cancellable,
    );
    return reply.effect;
  }

  async listSources(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<SourceDeviceInfo[]> {
    const reply = await this.call<{ sources?: SourceDeviceInfo[] }>(
      "ListSources",
      {},
      cancellable,
    );
    return reply.sources ?? [];
  }

  setSource(
    name: string | null,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<SourceReply> {
    return this.call<SourceReply>("SetSource", { name }, cancellable);
  }

  importVideo(
    path: string,
    select = true,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<SourceReply> {
    return this.call<SourceReply>("ImportVideo", { path, select }, cancellable);
  }

  async removeVideo(
    name: string,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    await this.call<{ ok: boolean }>("RemoveVideo", { name }, cancellable);
  }

  async listModels(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelInfo[]> {
    const reply = await this.call<{ models?: ModelInfo[] }>(
      "ListModels",
      {},
      cancellable,
    );
    return reply.models ?? [];
  }

  async setModel(
    id: string,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<string> {
    const reply = await this.call<{ model: string }>(
      "SetModel",
      { id },
      cancellable,
    );
    return reply.model;
  }

  async getPreview(
    maxWidth = 288,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<PreviewFrameInfo | null> {
    const reply = await this.call<{ frame?: PreviewFrameInfo | null }>(
      "GetPreview",
      { max_width: maxWidth },
      cancellable,
    );
    return reply.frame ?? null;
  }

  async resetDepthState(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    await this.call<{ ok: boolean }>("ResetDepthState", {}, cancellable);
  }

  async shutdown(cancellable: Gio.Cancellable | null = null): Promise<void> {
    await this.call<{ ok: boolean }>("Shutdown", {}, cancellable);
  }

  async fetchSnapshot(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<DaemonSnapshot> {
    const [status, effects, sources, models] = await Promise.all([
      this.getStatus(cancellable),
      this.listEffects(cancellable),
      this.listSources(cancellable),
      this.listModels(cancellable),
    ]);
    return { status, effects, sources, models };
  }
}
