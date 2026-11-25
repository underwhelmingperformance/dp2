// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describeFinishedJob, jobFromOutcomes } from "./modelText.js";
import type { ModelInfo, ModelJob } from "./types.js";

/**
 * Reports the end of each model job that this extension started, once,
 * whether a reply stream followed the job to its end or the job ended while
 * nothing followed it.
 */
export class JobReporter {
  /**
   * Jobs that this extension started and has not yet reported. The map
   * outlives the indicator: locking the screen destroys the indicator, and the
   * next indicator uses the map to follow those jobs again or to report how
   * they ended.
   */
  private readonly started: Map<number, ModelJob>;
  private readonly notify: (body: string) => void;
  /** Jobs that a reply stream of this indicator follows. */
  private readonly following: Set<number>;
  /** Jobs whose end has been reported. */
  private readonly reported: Set<number>;

  constructor(started: Map<number, ModelJob>, notify: (body: string) => void) {
    this.started = started;
    this.notify = notify;
    this.following = new Set();
    this.reported = new Set();
  }

  /** Whether jobs were started that have not been reported yet. */
  hasStarted(): boolean {
    return this.started.size > 0;
  }

  isFollowing(id: number): boolean {
    return this.following.has(id);
  }

  /** Records that a reply stream reported the unfinished `job`. */
  follow(job: ModelJob): void {
    if (this.reported.has(job.id)) {
      return;
    }
    this.started.set(job.id, job);
    this.following.add(job.id);
  }

  /** Records that a stream opened for the existing job `id`. */
  resume(id: number): void {
    this.following.add(id);
  }

  /**
   * Records that a stream failed. `id` is the job that it followed, if a
   * reply arrived. The failure usually means that the daemon restarted, and
   * a restarted daemon numbers its jobs from 1 again, so the job is forgotten
   * and earlier reports no longer identify a job.
   */
  streamFailed(id: number | null): void {
    if (id !== null) {
      this.following.delete(id);
      this.started.delete(id);
    }
    this.reported.clear();
  }

  /** Records that a stream for `id` could not open, because it had ended. */
  resumeFailed(id: number): void {
    this.following.delete(id);
  }

  /**
   * Reports the end of `job` once. A second follower of the same job, for
   * example one opened by a second click, reports nothing.
   */
  finished(job: ModelJob): void {
    this.started.delete(job.id);
    this.following.delete(job.id);
    if (this.reported.has(job.id)) {
      return;
    }
    this.reported.add(job.id);
    const description = describeFinishedJob(job);
    if (description) {
      this.notify(description);
    }
  }

  /**
   * Compares the started jobs with the daemon's unfinished `jobs` and
   * `models`. Reports the started jobs that ended while nothing followed
   * them, from the outcomes that they left on the models, and returns the
   * unfinished ones that no stream follows, for the caller to follow again.
   */
  reconcile(jobs: readonly ModelJob[], models: readonly ModelInfo[]): number[] {
    const unfinished = new Set(jobs.map((job) => job.id));
    const unfollowed: number[] = [];
    for (const [id, job] of this.started) {
      if (this.following.has(id)) {
        continue;
      }
      if (unfinished.has(id)) {
        unfollowed.push(id);
        continue;
      }
      const ended = jobFromOutcomes(id, models);
      if (ended) {
        this.finished(ended);
      } else if (job.kind === "refresh_models") {
        // A refresh with no cached models leaves no outcome.
        this.finished({ ...job, state: "finished", result: "done" });
      } else {
        this.started.delete(id);
      }
    }
    return unfollowed;
  }
}
