// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import * as Main from "resource:///org/gnome/shell/ui/main.js";
import type * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { populateModelMenu } from "./menus.js";
import { describeFinishedJob, type ModelInfo, type ModelJob } from "./types.js";
import type { Dp2VarlinkClient } from "./varlink.js";

const NOTIFICATION_TITLE = "Depth Pro 2 Camera";

/** Services that the model menu borrows from its indicator. */
export interface ModelMenuHost {
  client: Dp2VarlinkClient;
  cancellable: Gio.Cancellable;
  extensionPath(): string;
  logFailure(label: string): (err: unknown) => void;
  /** Re-reads the daemon state once a model job has finished. */
  refresh(): Promise<void>;
}

/**
 * Keeps the Model submenu in step with the daemon. Selecting a model or
 * refreshing the cache starts a job that the daemon owns. The controller
 * follows the job's reply stream, shows download progress in the menu, and
 * reports failures as notifications.
 */
export class ModelMenuController {
  private readonly menu: PopupMenu.PopupSubMenuMenuItem;
  private readonly host: ModelMenuHost;
  private models: ModelInfo[];
  private jobs: ModelJob[];
  private activeModel: string | null;

  constructor(menu: PopupMenu.PopupSubMenuMenuItem, host: ModelMenuHost) {
    this.menu = menu;
    this.host = host;
    this.models = [];
    this.jobs = [];
    this.activeModel = null;
  }

  /** Replaces the known models and jobs and redraws the menu. */
  update(
    models: ModelInfo[],
    jobs: ModelJob[],
    activeModel: string | null,
  ): void {
    this.models = models;
    this.jobs = jobs;
    this.activeModel = activeModel;
    this.render();
  }

  setActiveModel(activeModel: string | null): void {
    this.activeModel = activeModel;
  }

  /**
   * Re-reads models and jobs while any job is unfinished, so jobs started
   * elsewhere, for example from the command line, also show progress.
   */
  async pollJobs(): Promise<void> {
    if (this.jobs.length === 0) {
      return;
    }
    const { client, cancellable } = this.host;
    const [models, jobs] = await Promise.all([
      client.listModels(cancellable),
      client.listJobs(cancellable),
    ]);
    this.update(models, jobs, this.activeModel);
  }

  private render(): void {
    populateModelMenu(
      this.menu,
      this.host.extensionPath(),
      this.models,
      this.jobs,
      this.activeModel,
      (id) => void this.select(id).catch(this.host.logFailure("setModel")),
      () => void this.refreshAll().catch(this.host.logFailure("refreshModels")),
    );
  }

  private applyJobUpdate(job: ModelJob): void {
    const finished = job.state === "finished";
    this.jobs = [
      ...this.jobs.filter((known) => known.id !== job.id),
      ...(finished ? [] : [job]),
    ];
    this.models = this.models.map((model) =>
      model.id === job.model
        ? { ...model, job_id: finished ? null : job.id }
        : model,
    );
    this.render();
  }

  private async finish(job: Promise<ModelJob>): Promise<void> {
    const description = describeFinishedJob(await job);
    if (description) {
      Main.notify(NOTIFICATION_TITLE, description);
    }
    await this.host.refresh();
  }

  private select(id: string): Promise<void> {
    const { client, cancellable } = this.host;
    return this.finish(
      client.followSetModel(id, (job) => this.applyJobUpdate(job), cancellable),
    );
  }

  private refreshAll(): Promise<void> {
    const { client, cancellable } = this.host;
    return this.finish(
      client.followRefreshModels(
        (job) => this.applyJobUpdate(job),
        cancellable,
      ),
    );
  }
}
