// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type { JobId, ModelId, ModelInfo } from "./generated/wire.js";
import type { ModelsState } from "./state.js";

/** How a download that the ledger follows is getting on. */
export type JobTrack =
  | { state: "running"; model: ModelId; fraction: number | null }
  | { state: "failed"; model: ModelId; message: string | null };

/** A download that failed since the previous update. */
export interface DownloadFailure {
  model: ModelId;
  message: string | null;
}

function fractionOf(
  received: number | null,
  total: number | null,
): number | null {
  return received === null || total === null || total === 0
    ? null
    : received / total;
}

/**
 * Follows model downloads through the models stream. A finished job leaves
 * the stream's job list, and the ledger then reads how it ended from its
 * model's last job. A failure stays in the ledger until the user has seen it
 * or a new download of the same model starts.
 */
export class JobLedger {
  private readonly tracks = new Map<JobId, JobTrack>();

  /** Applies a models update and returns the downloads that just failed. */
  update(models: ModelsState): DownloadFailure[] {
    const running = new Set<JobId>();
    for (const job of models.jobs) {
      const model =
        job.model === null ? undefined : findModel(models.models, job.model);
      const downloading =
        job.stage === null
          ? job.received_bytes !== null || model?.state === "remote"
          : job.stage === "downloading";
      if (job.model === null || job.kind === "refresh_models" || !downloading) {
        continue;
      }
      this.forgetFailuresOf(job.model);
      running.add(job.id);
      this.tracks.set(job.id, {
        state: "running",
        model: job.model,
        fraction: fractionOf(job.received_bytes, job.total_bytes),
      });
    }

    const failures: DownloadFailure[] = [];
    for (const [id, track] of this.tracks) {
      if (track.state !== "running" || running.has(id)) {
        continue;
      }
      const outcome = findModel(models.models, track.model)?.last_job;
      if (outcome?.job_id === id && outcome.result === "failed") {
        this.tracks.set(id, {
          state: "failed",
          model: track.model,
          message: outcome.message,
        });
        failures.push({ model: track.model, message: outcome.message });
      } else {
        this.tracks.delete(id);
      }
    }
    return failures;
  }

  /** The newest running download, if there is one. */
  get download(): { model: ModelId; fraction: number | null } | null {
    let newest: { model: ModelId; fraction: number | null } | null = null;
    for (const track of this.tracks.values()) {
      if (track.state === "running") {
        newest = { model: track.model, fraction: track.fraction };
      }
    }
    return newest;
  }

  /** Whether a download failed and the user has not seen it yet. */
  get failed(): boolean {
    return [...this.tracks.values()].some((track) => track.state === "failed");
  }

  /** Records that the user has seen the failures. */
  acknowledge(): void {
    for (const [id, track] of this.tracks) {
      if (track.state === "failed") {
        this.tracks.delete(id);
      }
    }
  }

  /** Forgets everything, because the daemon stopped. */
  clear(): void {
    this.tracks.clear();
  }

  private forgetFailuresOf(model: ModelId): void {
    for (const [id, track] of this.tracks) {
      if (track.state === "failed" && track.model === model) {
        this.tracks.delete(id);
      }
    }
  }
}

function findModel(
  models: readonly ModelInfo[],
  id: ModelId,
): ModelInfo | undefined {
  return models.find((model) => model.id === id);
}
