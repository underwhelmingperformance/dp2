// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import {
  modelMenuState,
  type ModelMenuActions,
  type ModelMenuView,
} from "./modelState.js";
import type { ModelCatalogInfo, ModelInfo, ModelJob } from "./types.js";
import { describeError } from "./format.js";
import { JobReporter } from "./jobReports.js";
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
  private readonly reports: JobReporter;
  private catalog: ModelCatalogInfo;
  private jobs: ModelJob[];
  private activeModel: string | null;
  /** Whether the model stream has delivered an update and is still open. */
  private streaming: boolean;

  constructor(view: ModelMenuView, host: ModelMenuHost) {
    this.view = view;
    this.host = host;
    this.reports = new JobReporter(host.startedJobs, host.notify);
    this.catalog = { models: [], downloads_enabled: false };
    this.jobs = [];
    this.activeModel = null;
    this.streaming = false;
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
    for (const id of this.reports.reconcile(jobs, catalog.models)) {
      this.resume(id);
    }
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
  async watch(cancellable: Gio.Cancellable): Promise<void> {
    try {
      await this.host.client.watchModels((catalog, jobs) => {
        this.streaming = true;
        this.update(catalog, jobs, this.activeModel);
      }, cancellable);
    } finally {
      this.streaming = false;
    }
  }

  /**
   * Shows the models and jobs of a full snapshot. While the model stream
   * delivers updates, the snapshot can be older than the latest update, so
   * only its active model is used.
   */
  showSnapshot(
    catalog: ModelCatalogInfo,
    jobs: ModelJob[],
    activeModel: string | null,
  ): void {
    if (this.streaming) {
      this.setActiveModel(activeModel);
      return;
    }
    this.update(catalog, jobs, activeModel);
  }

  /**
   * Makes `id` the active model. While this controller already follows a
   * job switching to `id`, the daemon would return that job, so the request
   * is skipped.
   */
  select(id: string): void {
    const pending = this.catalog.models.find(
      (model) => model.id === id,
    )?.job_id;
    if (
      pending !== null &&
      pending !== undefined &&
      this.reports.isFollowing(pending)
    ) {
      return;
    }
    const { client, cancellable } = this.host;
    void this.run("switch the model", (onUpdate) =>
      client.followSetModel(id, onUpdate, cancellable),
    );
  }

  /** Refreshes the cache, unless this controller already follows a refresh. */
  refresh(): void {
    if (
      this.jobs.some(
        (job) =>
          job.kind === "refresh_models" && this.reports.isFollowing(job.id),
      )
    ) {
      return;
    }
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

  /** Whether this extension started jobs that it has not yet reported. */
  hasStartedJobs(): boolean {
    return this.reports.hasStarted();
  }

  private resume(id: number): void {
    const { client, cancellable } = this.host;
    this.reports.resume(id);
    client
      .followJob(id, (job) => this.applyJobUpdate(job), cancellable)
      .then(
        (job) => this.reports.finished(job),
        // The job finished before the stream opened. The next update
        // reports it from the outcome that it left on the models.
        () => this.reports.resumeFailed(id),
      )
      .finally(() => this.refreshHost());
  }

  private async run(
    action: string,
    start: (onUpdate: (job: ModelJob) => void) => Promise<ModelJob>,
  ): Promise<void> {
    let followed: number | null = null;
    try {
      this.reports.finished(
        await start((job) => {
          followed = job.id;
          this.applyJobUpdate(job);
        }),
      );
    } catch (err) {
      // The indicator was destroyed, for example by a screen lock. The job
      // keeps running, and the next indicator reports it from startedJobs.
      if (this.host.cancellable.is_cancelled()) {
        return;
      }
      this.reports.streamFailed(followed);
      this.reportError(action, err);
    }
    this.refreshHost();
  }

  private applyJobUpdate(job: ModelJob): void {
    const finished = job.state === "finished";
    if (!finished) {
      this.reports.follow(job);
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

  private reportError(action: string, err: unknown): void {
    if (this.host.cancellable.is_cancelled()) {
      return;
    }
    this.host.notify(`Could not ${action}: ${describeError(err)}`);
  }

  private refreshHost(): void {
    if (this.host.cancellable.is_cancelled()) {
      return;
    }
    void this.host.refresh();
  }
}
