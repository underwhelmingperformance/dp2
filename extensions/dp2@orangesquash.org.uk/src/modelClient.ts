// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import type { VarlinkChannel } from "./channel.js";
import type { ModelCatalogInfo, ModelJob } from "./types.js";

/**
 * The calls of the dp2 Varlink interface about models and model jobs.
 */
export class Dp2ModelClient {
  private readonly channel: VarlinkChannel;

  constructor(channel: VarlinkChannel) {
    this.channel = channel;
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

  /**
   * Follows the daemon's models and unfinished jobs, passing every state to
   * `onUpdate`, until the stream ends or `cancellable` is cancelled.
   */
  watchModels(
    onUpdate: (catalog: ModelCatalogInfo, jobs: ModelJob[]) => void,
    cancellable: Gio.Cancellable | null = null,
  ): Promise<void> {
    return this.channel.exchange<
      Partial<ModelCatalogInfo> & { jobs?: ModelJob[] }
    >(
      "WatchModels",
      {},
      true,
      (reply) =>
        onUpdate(
          {
            models: reply.models ?? [],
            downloads_enabled: reply.downloads_enabled ?? false,
          },
          reply.jobs ?? [],
        ),
      cancellable,
    );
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
}
