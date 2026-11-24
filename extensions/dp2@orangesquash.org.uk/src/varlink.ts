// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";

import { INTERFACE_NAME, decodeReply, encodeCall } from "./protocol.js";
import { connectUnix, readUntilNul, writeAllBytes } from "./socket.js";
import type {
  DaemonSnapshot,
  EffectInfo,
  EffectSettings,
  ModelInfo,
  ModelJob,
  PreviewFrameInfo,
  SourceDeviceInfo,
  SourceReply,
  StatusSnapshot,
} from "./types.js";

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

  /**
   * Sends one method call and passes each reply to `onReply`. Without `more`
   * the daemon sends a single reply. With `more` it keeps sending replies
   * until one has `continues` unset or false.
   */
  private async exchange<T extends object>(
    method: string,
    parameters: Record<string, unknown>,
    more: boolean,
    onReply: (reply: T) => void,
    cancellable: Gio.Cancellable | null,
  ): Promise<void> {
    const connection = await connectUnix(this.path, cancellable);

    try {
      await writeAllBytes(
        connection.get_output_stream(),
        encodeCall(method, parameters, more),
        cancellable,
      );

      const dataIn = new Gio.DataInputStream({
        base_stream: connection.get_input_stream(),
      });
      for (;;) {
        const raw = await readUntilNul(dataIn, cancellable);
        const reply = decodeReply<T>(method, raw);
        onReply(reply.parameters);
        if (!more || !reply.continues) {
          return;
        }
        // read_upto leaves the NUL terminator in the stream.
        dataIn.read_byte(cancellable);
      }
    } finally {
      try {
        connection.close(null);
      } catch {
        // Connection already closed.
      }
    }
  }

  async call<T extends object>(
    method: string,
    parameters: Record<string, unknown> = {},
    cancellable: Gio.Cancellable | null = null,
  ): Promise<T> {
    let reply: T | undefined;
    await this.exchange<T>(
      method,
      parameters,
      false,
      (value) => {
        reply = value;
      },
      cancellable,
    );
    if (reply === undefined) {
      throw new Error(`No Varlink reply for ${method}`);
    }
    return reply;
  }

  /**
   * Calls a job-returning method with `more` and `notify_job_changes`, passes
   * every job update to `onUpdate`, and resolves with the finished job.
   */
  private async followJob(
    method: string,
    parameters: Record<string, unknown>,
    onUpdate: (job: ModelJob) => void,
    cancellable: Gio.Cancellable | null,
  ): Promise<ModelJob> {
    let last: ModelJob | undefined;
    await this.exchange<{ job: ModelJob }>(
      method,
      { ...parameters, notify_job_changes: true },
      true,
      ({ job }) => {
        last = job;
        onUpdate(job);
      },
      cancellable,
    );
    if (last?.state !== "finished") {
      throw new Error(`${method} ended before its job finished`);
    }
    return last;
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

  /**
   * Queues a job that makes `id` the active model, downloading it first when
   * it is not on disk, and resolves with the job once it has finished.
   */
  followSetModel(
    id: string,
    onUpdate: (job: ModelJob) => void,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelJob> {
    return this.followJob("SetModel", { id }, onUpdate, cancellable);
  }

  /**
   * Queues a job that refreshes every cached model and resolves with the job
   * once it has finished.
   */
  followRefreshModels(
    onUpdate: (job: ModelJob) => void,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelJob> {
    return this.followJob("RefreshModels", {}, onUpdate, cancellable);
  }

  async listJobs(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelJob[]> {
    const reply = await this.call<{ jobs?: ModelJob[] }>(
      "ListJobs",
      {},
      cancellable,
    );
    return reply.jobs ?? [];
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
    const [status, effects, sources, models, jobs] = await Promise.all([
      this.getStatus(cancellable),
      this.listEffects(cancellable),
      this.listSources(cancellable),
      this.listModels(cancellable),
      this.listJobs(cancellable),
    ]);
    return { status, effects, sources, models, jobs };
  }
}
