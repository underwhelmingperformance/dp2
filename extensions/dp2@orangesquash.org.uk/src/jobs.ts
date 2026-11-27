// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type { JobId, JobResult, ModelId, ModelJob } from "./generated/wire.js";

/** Where a job is in its life. */
export type JobPhase =
  | { state: "waiting" }
  | {
      state: "running";
      progress: { received: number; total: number | null } | null;
    }
  | { state: "finished"; result: JobResult; message: string | null };

/** A model job. Selection, download and restart jobs always have a model. */
export type Job =
  | {
      id: JobId;
      kind: "select_model" | "download_model" | "restart_model";
      model: ModelId;
      phase: JobPhase;
    }
  | { id: JobId; kind: "refresh_models"; phase: JobPhase };

/** A job reply lacks a field that the job's kind or state requires. */
export class InvalidJobError extends Error {
  readonly job: JobId;
  readonly missing: "model" | "result";

  constructor(job: JobId, missing: "model" | "result") {
    super(`dp2 sent job ${job} without its ${missing}`);
    this.job = job;
    this.missing = missing;
  }
}

function phaseOf(job: ModelJob): JobPhase {
  switch (job.state) {
    case "waiting":
      return { state: "waiting" };
    case "running":
      return {
        state: "running",
        progress:
          job.received_bytes === null
            ? null
            : { received: job.received_bytes, total: job.total_bytes },
      };
    case "finished":
      if (job.result === null) {
        throw new InvalidJobError(job.id, "result");
      }
      return { state: "finished", result: job.result, message: job.message };
  }
}

/**
 * Converts a job from the wire. A selection, download or restart job without a
 * model,
 * or a finished job without a result, raises an {@link InvalidJobError}.
 */
export function jobFrom(job: ModelJob): Job {
  const phase = phaseOf(job);
  if (job.kind === "refresh_models") {
    return { id: job.id, kind: job.kind, phase };
  }
  if (job.model === null) {
    throw new InvalidJobError(job.id, "model");
  }
  return { id: job.id, kind: job.kind, model: job.model, phase };
}
