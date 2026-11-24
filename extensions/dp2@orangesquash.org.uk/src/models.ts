// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Gio from "gi://Gio";

import {
  describeFinishedJob,
  modelDisplayLabel,
  modelIconName,
  modelStatusSuffix,
  type ModelInfo,
  type ModelJob,
} from "./types.js";
import type { Dp2VarlinkClient } from "./varlink.js";

/** One model in the Model submenu. */
export interface ModelRow {
  id: string;
  label: string;
  iconName: string;
  active: boolean;
}

/** A menu item that cancels an unfinished job. */
export interface CancelRow {
  jobId: number;
  label: string;
}

/** Everything that the Model submenu shows. */
export interface ModelMenuState {
  /** The submenu's own label. */
  title: string;
  /** The icon of the active model, or null when no model is active. */
  activeIconName: string | null;
  rows: ModelRow[];
  cancels: CancelRow[];
}

/** Draws the Model submenu. */
export interface ModelMenuView {
  render(state: ModelMenuState): void;
}

/** What the user can do in the Model submenu. */
export interface ModelMenuActions {
  select(id: string): void;
  cancel(jobId: number): void;
  refresh(): void;
}

/** Services that the model menu borrows from its indicator. */
export interface ModelMenuHost {
  client: Pick<
    Dp2VarlinkClient,
    | "followSetModel"
    | "followRefreshModels"
    | "followJob"
    | "cancelJob"
    | "listModels"
    | "listJobs"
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
}

/**
 * Given the daemon's models and unfinished jobs, returns what the Model
 * submenu shows.
 */
export function modelMenuState(
  models: readonly ModelInfo[],
  jobs: readonly ModelJob[],
  activeModelId: string | null,
): ModelMenuState {
  const active = models.find((model) => model.id === activeModelId);
  const cancels = jobs.map((job) => {
    const target = models.find((model) => model.id === job.model);
    return {
      jobId: job.id,
      label:
        job.kind === "refresh_models"
          ? "Cancel Refresh"
          : `Cancel ${target ? modelDisplayLabel(target) : (job.model ?? "Model Switch")}`,
    };
  });
  return {
    title: active ? `Model: ${modelDisplayLabel(active)}` : "Model",
    activeIconName: active ? modelIconName(active) : null,
    rows: models.map((model) => ({
      id: model.id,
      label: `${modelDisplayLabel(model)}${modelStatusSuffix(model, jobs)}`,
      iconName: modelIconName(model),
      active: model.id === activeModelId,
    })),
    cancels,
  };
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
  private models: ModelInfo[];
  private jobs: ModelJob[];
  private activeModel: string | null;

  constructor(view: ModelMenuView, host: ModelMenuHost) {
    this.view = view;
    this.host = host;
    this.following = new Set();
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
    this.reconcileStartedJobs();
    this.render();
  }

  setActiveModel(activeModel: string | null): void {
    if (activeModel === this.activeModel) {
      return;
    }
    this.activeModel = activeModel;
    this.render();
  }

  /**
   * Re-reads models and jobs. The indicator calls this while its menu is
   * open, so jobs started elsewhere, for example from the command line, also
   * show their progress.
   */
  async pollJobs(): Promise<void> {
    const { client, cancellable } = this.host;
    const [models, jobs] = await Promise.all([
      client.listModels(cancellable),
      client.listJobs(cancellable),
    ]);
    this.update(models, jobs, this.activeModel);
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

  cancel(jobId: number): void {
    const { client, cancellable } = this.host;
    client
      .cancelJob(jobId, cancellable)
      .catch((err: unknown) => this.reportError("cancel the job", err));
  }

  private render(): void {
    this.view.render(modelMenuState(this.models, this.jobs, this.activeModel));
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
      const model = this.models.find((candidate) => candidate.id === job.model);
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
    this.models = this.models.map((model) =>
      model.id === job.model
        ? { ...model, job_id: finished ? null : job.id }
        : model,
    );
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
