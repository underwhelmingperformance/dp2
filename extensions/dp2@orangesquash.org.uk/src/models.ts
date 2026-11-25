// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import {
  modelMenuState,
  type ModelMenuActions,
  type ModelMenuView,
} from "./modelState.js";
import {
  describeFinishedJob,
  type ModelCatalogInfo,
  type ModelInfo,
  type ModelJob,
} from "./types.js";
import type { Dp2ModelClient } from "./modelClient.js";

/** Services that the model menu borrows from its indicator. */
export interface ModelMenuHost {
  client: Pick<
    Dp2ModelClient,
    | "followSetModel"
    | "followRefreshModels"
    | "followJob"
    | "cancelJob"
    | "removeModel"
    | "watchModels"
  >;
  cancellable: Gio.Cancellable;
  /**
   * Jobs that this extension started and has not yet reported. The map must
   * outlive the indicator: locking the screen destroys the indicator, and the
   * next indicator uses the map to follow those jobs again or to report how
   * they ended.
   */
  startedJobs: Map<number, ModelJob>;
  notify(body: string): void;
  /** Re-reads the daemon state once a model job has finished. */
  refresh(): Promise<void>;
  /** Called with the unfinished jobs whenever they may have changed. */
  jobsChanged(jobs: readonly ModelJob[]): void;
}

/**
 * Keeps the Model submenu in step with the daemon. Selecting a model or
 * refreshing the cache starts a job that the daemon owns. The controller
 * follows the job's reply stream, shows its progress in the menu, and reports
 * failures as notifications.
 */
export class ModelMenuController implements ModelMenuActions {
  private readonly view: ModelMenuView;
  private readonly host: ModelMenuHost;
  private readonly following: Set<number>;
  private catalog: ModelCatalogInfo;
  private jobs: ModelJob[];
  private activeModel: string | null;

  constructor(view: ModelMenuView, host: ModelMenuHost) {
    this.view = view;
    this.host = host;
    this.following = new Set();
    this.catalog = { models: [], downloads_enabled: false };
    this.jobs = [];
    this.activeModel = null;
  }

  /** Replaces the known models and jobs and redraws the menu. */
  update(
    catalog: ModelCatalogInfo,
    jobs: ModelJob[],
    activeModel: string | null,
  ): void {
    this.catalog = catalog;
    this.jobs = jobs;
    this.activeModel = activeModel;
    this.reconcileStartedJobs();
    this.render();
    this.host.jobsChanged(jobs);
  }

  setActiveModel(activeModel: string | null): void {
    if (activeModel === this.activeModel) {
      return;
    }
    this.activeModel = activeModel;
    this.render();
  }

  /**
   * Follows the daemon's models and jobs until the stream ends or
   * `cancellable` is cancelled. The indicator runs this while its menu is
   * open, so jobs started elsewhere, for example from the command line, also
   * show their progress.
   */
  watch(cancellable: Gio.Cancellable): Promise<void> {
    return this.host.client.watchModels(
      (catalog, jobs) => this.update(catalog, jobs, this.activeModel),
      cancellable,
    );
  }

  select(id: string): void {
    const { client, cancellable } = this.host;
    void this.run("switch the model", (onUpdate) =>
      client.followSetModel(id, onUpdate, cancellable),
    );
  }

  refresh(): void {
    const { client, cancellable } = this.host;
    void this.run("refresh the models", (onUpdate) =>
      client.followRefreshModels(onUpdate, cancellable),
    );
  }

  remove(id: string): void {
    const { client, cancellable } = this.host;
    client
      .removeModel(id, cancellable)
      .catch((err: unknown) => this.reportError("remove the model", err))
      .finally(() => this.refreshHost());
  }

  cancel(jobId: number): void {
    const { client, cancellable } = this.host;
    client
      .cancelJob(jobId, cancellable)
      .catch((err: unknown) => this.reportError("cancel the job", err));
  }

  private render(): void {
    this.view.render(modelMenuState(this.catalog, this.jobs, this.activeModel));
  }

  /**
   * Follows started jobs that are still unfinished but that no reply stream
   * of this controller follows, and reports started jobs that finished while
   * nothing followed them.
   */
  private reconcileStartedJobs(): void {
    const unfinished = new Set(this.jobs.map((job) => job.id));
    const { startedJobs } = this.host;
    for (const [id, job] of startedJobs) {
      if (this.following.has(id)) {
        continue;
      }
      if (unfinished.has(id)) {
        this.resume(id);
        continue;
      }
      startedJobs.delete(id);
      const model = this.catalog.models.find(
        (candidate) => candidate.id === job.model,
      );
      if (job.kind === "select_model" && model?.last_error) {
        this.host.notify(model.last_error);
      }
    }
  }

  private resume(id: number): void {
    const { client, cancellable } = this.host;
    this.following.add(id);
    client
      .followJob(id, (job) => this.applyJobUpdate(job), cancellable)
      .then(
        (job) => this.finished(job),
        // The job finished before the stream opened. The next update
        // reports it from the model's last error.
        () => this.following.delete(id),
      )
      .finally(() => this.refreshHost());
  }

  private async run(
    action: string,
    start: (onUpdate: (job: ModelJob) => void) => Promise<ModelJob>,
  ): Promise<void> {
    try {
      this.finished(await start((job) => this.applyJobUpdate(job)));
    } catch (err) {
      this.reportError(action, err);
    }
    this.refreshHost();
  }

  private applyJobUpdate(job: ModelJob): void {
    const finished = job.state === "finished";
    if (!finished) {
      this.host.startedJobs.set(job.id, job);
      this.following.add(job.id);
    }
    this.jobs = [
      ...this.jobs.filter((known) => known.id !== job.id),
      ...(finished ? [] : [job]),
    ];
    const models = this.catalog.models.map((model: ModelInfo) =>
      model.id === job.model
        ? { ...model, job_id: finished ? null : job.id }
        : model,
    );
    this.catalog = { ...this.catalog, models };
    this.render();
  }

  private finished(job: ModelJob): void {
    this.host.startedJobs.delete(job.id);
    this.following.delete(job.id);
    const description = describeFinishedJob(job);
    if (description) {
      this.host.notify(description);
    }
  }

  private reportError(action: string, err: unknown): void {
    if (this.host.cancellable.is_cancelled()) {
      return;
    }
    const message = err instanceof Error ? err.message : String(err);
    this.host.notify(`Could not ${action}: ${message}`);
  }

  private refreshHost(): void {
    if (this.host.cancellable.is_cancelled()) {
      return;
    }
    void this.host.refresh();
  }
}
