// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { ModelMenuController, type ModelMenuHost } from "../src/models.js";
import { modelMenuState, type ModelMenuState } from "../src/modelState.js";
import type { ModelCatalogInfo, ModelInfo, ModelJob } from "../src/types.js";
import { flushMicrotasks } from "./fakes.js";

function model(overrides: Partial<ModelInfo> = {}): ModelInfo {
  return {
    id: "s",
    name: "Depth Pro 2 S",
    description: "Fast model",
    size_label: "24M",
    tier: "small",
    streaming: false,
    state: "remote",
    job_id: null,
    last_error: null,
    removable: false,
    ...overrides,
  };
}

function job(overrides: Partial<ModelJob> = {}): ModelJob {
  return {
    id: 4,
    kind: "select_model",
    model: "s",
    state: "running",
    result: null,
    received_bytes: null,
    total_bytes: null,
    message: null,
    refresh_results: [],
    ...overrides,
  };
}

function catalog(
  models: ModelInfo[],
  downloadsEnabled = true,
): ModelCatalogInfo {
  return { models, downloads_enabled: downloadsEnabled };
}

type JobFollower = (onUpdate: (job: ModelJob) => void) => Promise<ModelJob>;

/** A model menu controller wired to a recording view and a scripted client. */
class Harness {
  readonly rendered: ModelMenuState[];
  readonly notes: string[];
  readonly startedJobs: Map<number, ModelJob>;
  readonly followed: number[];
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
      cancellable: { cancel: () => {}, is_cancelled: () => false },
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

it("lists models with their status, the active model and job cancellation", () => {
  const state = modelMenuState(
    catalog([
      model({ state: "local", removable: true }),
      model({ id: "b", tier: "base", size_label: "97M", job_id: 4 }),
    ]),
    [
      job({ model: "b", received_bytes: 25, total_bytes: 100 }),
      job({ id: 5, kind: "refresh_models", model: null, state: "waiting" }),
    ],
    "s",
  );

  expect(state).toStrictEqual({
    title: "Model: Small (24M)",
    activeIconName: "dp2-model-s-symbolic",
    rows: [
      {
        id: "s",
        label: "Small (24M)",
        iconName: "dp2-model-s-symbolic",
        active: true,
        sensitive: true,
      },
      {
        id: "b",
        label: "Base (97M) · 25%",
        iconName: "dp2-model-b-symbolic",
        active: false,
        sensitive: true,
      },
    ],
    cancels: [
      { jobId: 4, label: "Cancel Base (97M)" },
      { jobId: 5, label: "Cancel Refresh" },
    ],
    removals: [{ id: "s", label: "Remove Small (24M) Download" }],
    refreshSensitive: true,
    notice: null,
  });
});

it("disables what needs a download when downloads are disabled", () => {
  const state = modelMenuState(
    catalog(
      [
        model({ state: "local" }),
        model({ id: "b", tier: "base", size_label: "97M" }),
      ],
      false,
    ),
    [],
    null,
  );

  expect(state).toStrictEqual({
    title: "Model",
    activeIconName: null,
    rows: [
      {
        id: "s",
        label: "Small (24M)",
        iconName: "dp2-model-s-symbolic",
        active: false,
        sensitive: true,
      },
      {
        id: "b",
        label: "Base (97M) · Not Downloaded",
        iconName: "dp2-model-b-symbolic",
        active: false,
        sensitive: false,
      },
    ],
    cancels: [],
    removals: [],
    refreshSensitive: false,
    notice: "Downloads are disabled (--no-auto-download)",
  });
});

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
    h.notes,
    h.startedJobs,
  ]).toStrictEqual([
    ["Small (24M) · Download", "Small (24M) · 50%", "Small (24M) · Download"],
    ["checksum mismatch"],
    new Map(),
  ]);
});

it("reports a request that the daemon rejects", async () => {
  const h = new Harness();
  h.setModel = () =>
    Promise.reject(
      new Error("uk.org.orangesquash.dp2.ModelFailed: downloads are disabled"),
    );
  const controller = h.controller();

  controller.select("s");
  await flushMicrotasks();

  expect(h.notes).toStrictEqual([
    "Could not switch the model: uk.org.orangesquash.dp2.ModelFailed: downloads are disabled",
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
    catalog([model({ last_error: "checksum mismatch" })]),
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
