// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { ModelMenuController, type ModelMenuHost } from "../src/models.js";
import { VarlinkReplyError } from "../src/protocol.js";
import type { ModelMenuState } from "../src/modelState.js";
import type { ModelCatalogInfo, ModelInfo, ModelJob } from "../src/types.js";
import { flushMicrotasks } from "./fakes.js";
import {
  catalog,
  failedSelection,
  job as anyJob,
  model as localModel,
} from "./fixtures.js";

/** A Small model that is not downloaded, with `overrides`. */
function model(overrides: Partial<ModelInfo> = {}): ModelInfo {
  return localModel({ state: "remote", ...overrides });
}

function job(overrides: Partial<ModelJob> = {}): ModelJob {
  return anyJob({ id: 4, ...overrides });
}

type JobFollower = (onUpdate: (job: ModelJob) => void) => Promise<ModelJob>;

/** A model menu controller wired to a recording view and a scripted client. */
class Harness {
  readonly rendered: ModelMenuState[];
  readonly notes: string[];
  readonly startedJobs: Map<number, ModelJob>;
  readonly followed: number[];
  /** Set to true to simulate the indicator being destroyed. */
  cancelled: boolean;
  setModel: JobFollower;
  followExisting: JobFollower;
  watchModels: (
    onUpdate: (catalog: ModelCatalogInfo, jobs: ModelJob[]) => void,
  ) => Promise<void>;

  constructor(startedJobs = new Map<number, ModelJob>()) {
    this.rendered = [];
    this.notes = [];
    this.startedJobs = startedJobs;
    this.followed = [];
    this.cancelled = false;
    this.setModel = () => Promise.reject(new Error("unexpected SetModel"));
    this.followExisting = () => Promise.reject(new Error("unexpected GetJob"));
    this.watchModels = () =>
      Promise.reject(new Error("unexpected WatchModels"));
  }

  controller(): ModelMenuController {
    const host: ModelMenuHost = {
      client: {
        followSetModel: (_id, onUpdate) => this.setModel(onUpdate),
        followRefreshModels: () => Promise.reject(new Error("unexpected")),
        followJob: (id, onUpdate) => {
          this.followed.push(id);
          return this.followExisting(onUpdate);
        },
        cancelJob: () => Promise.resolve(),
        removeModel: () => Promise.resolve(),
        watchModels: (onUpdate) => this.watchModels(onUpdate),
      },
      cancellable: {
        cancel: () => {
          this.cancelled = true;
        },
        is_cancelled: () => this.cancelled,
      },
      startedJobs: this.startedJobs,
      notify: (body) => this.notes.push(body),
      refresh: () => Promise.resolve(),
      jobsChanged: () => {},
    };
    return new ModelMenuController(
      { render: (state) => this.rendered.push(state) },
      host,
    );
  }

  lastRendered(): ModelMenuState | undefined {
    return this.rendered.at(-1);
  }
}

it("shows a selection job's progress and reports its failure", async () => {
  const h = new Harness();
  h.setModel = (onUpdate) => {
    onUpdate(job({ received_bytes: 50, total_bytes: 100 }));
    const failed = job({
      state: "finished",
      result: "failed",
      message: "checksum mismatch",
    });
    onUpdate(failed);
    return Promise.resolve(failed);
  };
  const controller = h.controller();
  controller.update(catalog([model()]), [], null);

  controller.select("s");
  await flushMicrotasks();

  expect([
    h.rendered.map((state) => state.rows[0]?.label),
    h.rendered[1],
    h.notes,
    h.startedJobs,
  ]).toStrictEqual([
    ["Small (24M) · Download", "Small (24M) · 50%", "Small (24M) · Download"],
    {
      title: "Model",
      activeIconName: null,
      rows: [
        {
          id: "s",
          label: "Small (24M) · 50%",
          iconName: "dp2-model-s-symbolic",
          active: false,
          sensitive: true,
        },
      ],
      cancels: [{ jobId: 4, label: "Cancel Small (24M)" }],
      removals: [],
      refreshSensitive: true,
      notice: null,
    },
    ["checksum mismatch"],
    new Map(),
  ]);
});

it("reports a request that the daemon rejects", async () => {
  const h = new Harness();
  h.setModel = () =>
    Promise.reject(
      new VarlinkReplyError("uk.org.orangesquash.dp2.DownloadDisabled", {
        id: "s",
      }),
    );
  const controller = h.controller();

  controller.select("s");
  await flushMicrotasks();

  expect(h.notes).toStrictEqual([
    "Could not switch the model: Downloads are disabled, so this model cannot be downloaded.",
  ]);
});

it("follows a job that an earlier indicator started and reports how it ended", async () => {
  const running = job({ received_bytes: 10, total_bytes: 100 });
  const h = new Harness(new Map([[4, running]]));
  h.followExisting = () =>
    Promise.resolve(
      job({ state: "finished", result: "failed", message: "disk full" }),
    );
  const controller = h.controller();

  controller.update(catalog([model({ job_id: 4 })]), [running], null);
  controller.update(catalog([model({ job_id: 4 })]), [running], null);
  await flushMicrotasks();

  expect([h.followed, h.notes, h.startedJobs]).toStrictEqual([
    [4],
    ["disk full"],
    new Map(),
  ]);
});

it("reports the error of a started job that finished while nothing followed it", () => {
  const h = new Harness(new Map([[4, job()]]));
  const controller = h.controller();

  controller.update(
    catalog([model({ last_job: failedSelection(4, "checksum mismatch") })]),
    [],
    null,
  );

  expect([h.followed, h.notes, h.startedJobs]).toStrictEqual([
    [],
    ["checksum mismatch"],
    new Map(),
  ]);
});

it("redraws when the active model changes, and only then", () => {
  const h = new Harness();
  const controller = h.controller();
  controller.update(catalog([model({ state: "local" })]), [], null);

  controller.setActiveModel(null);
  controller.setActiveModel("s");

  expect(h.rendered.map((state) => state.title)).toStrictEqual([
    "Model",
    "Model: Small (24M)",
  ]);
});

it("shows every state from the model stream", async () => {
  const h = new Harness();
  h.watchModels = (onUpdate) => {
    onUpdate(catalog([model()]), []);
    onUpdate(catalog([model({ job_id: 4 })]), [
      job({ received_bytes: 3, total_bytes: 4 }),
    ]);
    return Promise.resolve();
  };
  const controller = h.controller();

  await controller.watch({ cancel: () => {}, is_cancelled: () => false });

  expect(h.rendered.map((state) => state.rows[0]?.label)).toStrictEqual([
    "Small (24M) · Download",
    "Small (24M) · 75%",
  ]);
});

it("follows nothing new when a downloading model is selected again", async () => {
  const h = new Harness();
  let calls = 0;
  h.setModel = (onUpdate) => {
    calls += 1;
    onUpdate(job({ received_bytes: 1, total_bytes: 4 }));
    return new Promise<ModelJob>(() => {});
  };
  const controller = h.controller();
  controller.update(catalog([model()]), [], null);

  controller.select("s");
  await flushMicrotasks();
  controller.select("s");
  await flushMicrotasks();

  expect(calls).toBe(1);
});

it("reports a refresh that finished while nothing followed it from its outcomes", () => {
  const refresh = job({ id: 9, kind: "refresh_models", model: null });
  const h = new Harness(new Map([[9, refresh]]));
  const controller = h.controller();

  controller.update(
    catalog([
      model({
        state: "local",
        last_job: {
          job_id: 9,
          kind: "refresh_models",
          result: "done",
          refresh_status: "fallback_cached",
          message: "offline",
        },
      }),
    ]),
    [],
    null,
  );

  expect([h.notes, h.startedJobs]).toStrictEqual([
    ["1 kept the cached copy\ns: offline"],
    new Map(),
  ]);
});

it("keeps a started job for the next indicator when this one is destroyed", async () => {
  const h = new Harness();
  const running = job({ received_bytes: 1, total_bytes: 4 });
  h.setModel = (onUpdate) => {
    onUpdate(running);
    h.cancelled = true;
    return Promise.reject(new Error("Operation was cancelled"));
  };
  const controller = h.controller();
  controller.update(catalog([model()]), [], null);

  controller.select("s");
  await flushMicrotasks();

  expect([h.startedJobs, h.notes]).toStrictEqual([new Map([[4, running]]), []]);
});
