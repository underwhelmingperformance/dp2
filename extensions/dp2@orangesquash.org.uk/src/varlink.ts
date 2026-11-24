// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";
import GLib from "gi://GLib";

import {
  REPLY_TIMEOUT_MS,
  VarlinkChannel,
  type VarlinkConnector,
} from "./channel.js";
import { INTERFACE_NAME } from "./protocol.js";
import { connectUnixSocket } from "./socket.js";
import type {
  DaemonSnapshot,
  EffectInfo,
  EffectSettings,
  ModelCatalogInfo,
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
  private readonly channel: VarlinkChannel;

  constructor(
    socketPath: string = resolveSocketPath(),
    connect: VarlinkConnector = connectUnixSocket,
    replyTimeoutMs: number = REPLY_TIMEOUT_MS,
  ) {
    this.channel = new VarlinkChannel(socketPath, connect, replyTimeoutMs);
  }

  get socketPath(): string {
    return this.channel.socketPath;
  }

  /**
   * Calls a job-returning method with `more` and `notify_job_changes`, passes
   * every job update to `onUpdate`, and resolves with the finished job.
   */
  private async followJobReplies(
    method: string,
    parameters: Record<string, unknown>,
    onUpdate: (job: ModelJob) => void,
    cancellable: Gio.Cancellable | null,
  ): Promise<ModelJob> {
    let last: ModelJob | undefined;
    await this.channel.exchange<{ job: ModelJob }>(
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
    const reply = await this.channel.call<{ status: StatusSnapshot }>(
      "GetStatus",
      {},
      cancellable,
    );
    return reply.status;
  }

  async listEffects(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<EffectInfo[]> {
    const reply = await this.channel.call<{ effects?: EffectInfo[] }>(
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
    const reply = await this.channel.call<{ effect: EffectSettings }>(
      "SetEffect",
      { effect },
      cancellable,
    );
    return reply.effect;
  }

  async listSources(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<SourceDeviceInfo[]> {
    const reply = await this.channel.call<{ sources?: SourceDeviceInfo[] }>(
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
    return this.channel.call<SourceReply>("SetSource", { name }, cancellable);
  }

  importVideo(
    path: string,
    select = true,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<SourceReply> {
    return this.channel.call<SourceReply>(
      "ImportVideo",
      { path, select },
      cancellable,
    );
  }

  async removeVideo(
    name: string,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    await this.channel.call<{ ok: boolean }>(
      "RemoveVideo",
      { name },
      cancellable,
    );
  }

  async listModels(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelCatalogInfo> {
    const reply = await this.channel.call<Partial<ModelCatalogInfo>>(
      "ListModels",
      {},
      cancellable,
    );
    return {
      models: reply.models ?? [],
      downloads_enabled: reply.downloads_enabled ?? false,
    };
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
    return this.followJobReplies("SetModel", { id }, onUpdate, cancellable);
  }

  /**
   * Queues a job that refreshes every cached model and resolves with the job
   * once it has finished.
   */
  followRefreshModels(
    onUpdate: (job: ModelJob) => void,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelJob> {
    return this.followJobReplies("RefreshModels", {}, onUpdate, cancellable);
  }

  /**
   * Follows the unfinished job `id`, which another client or an earlier
   * indicator may have started, and resolves with the job once it has
   * finished.
   */
  followJob(
    id: number,
    onUpdate: (job: ModelJob) => void,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelJob> {
    return this.followJobReplies("GetJob", { id }, onUpdate, cancellable);
  }

  /** Removes the downloaded copy of model `id` from the daemon's cache. */
  async removeModel(
    id: string,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    await this.channel.call<{ ok: boolean }>(
      "RemoveModel",
      { id },
      cancellable,
    );
  }

  async cancelJob(
    id: number,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    await this.channel.call<{ ok: boolean }>("CancelJob", { id }, cancellable);
  }

  async listJobs(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<ModelJob[]> {
    const reply = await this.channel.call<{ jobs?: ModelJob[] }>(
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
    const reply = await this.channel.call<{ frame?: PreviewFrameInfo | null }>(
      "GetPreview",
      { max_width: maxWidth },
      cancellable,
    );
    return reply.frame ?? null;
  }

  async resetDepthState(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    await this.channel.call<{ ok: boolean }>(
      "ResetDepthState",
      {},
      cancellable,
    );
  }

  /** Stops the camera: the daemon releases its input and closes the virtual camera. */
  async stop(cancellable: Gio.Cancellable | null = null): Promise<void> {
    await this.channel.call<{ ok: boolean }>("Stop", {}, cancellable);
  }

  /** Starts a stopped camera, opening the selected source again. */
  async start(cancellable: Gio.Cancellable | null = null): Promise<void> {
    await this.channel.call<{ ok: boolean }>("Start", {}, cancellable);
  }

  async fetchSnapshot(
    cancellable: Gio.Cancellable | null = null,
  ): Promise<DaemonSnapshot> {
    const [status, effects, sources, catalog, jobs] = await Promise.all([
      this.getStatus(cancellable),
      this.listEffects(cancellable),
      this.listSources(cancellable),
      this.listModels(cancellable),
      this.listJobs(cancellable),
    ]);
    return { status, effects, sources, catalog, jobs };
  }
}
