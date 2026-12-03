// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { expect, it } from "vitest";

import { JobLedger } from "../src/jobLedger.js";
import { catalogue, job, model, models } from "./daemon.js";

it("reports a failed download once, until the user sees it", () => {
  const ledger = new JobLedger();
  const running = job({
    id: 5,
    model: "b",
    received_bytes: 10,
    total_bytes: 100,
  });
  const failedModel = model("b", {
    last_job: {
      job_id: 5,
      kind: "download_model",
      result: "failed",
      message: "offline",
    },
  });

  const started = ledger.update(models(catalogue(), [running]));
  const ended = ledger.update(models([failedModel]));
  const again = ledger.update(models([failedModel]));
  const seen = { failed: ledger.failed, download: ledger.download };
  ledger.acknowledge();

  expect({
    started,
    ended,
    again,
    seen,
    afterwards: ledger.failed,
  }).toStrictEqual({
    started: [],
    ended: [{ model: "b", message: "offline" }],
    again: [],
    seen: { failed: true, download: null },
    afterwards: false,
  });
});

it("forgets a finished download", () => {
  const ledger = new JobLedger();
  ledger.update(
    models(catalogue(), [
      job({ id: 6, model: "s", received_bytes: 1, total_bytes: 2 }),
    ]),
  );

  const ended = ledger.update(
    models([
      model("s", {
        state: "local",
        last_job: { job_id: 6, kind: "download_model", result: "done" },
      }),
    ]),
  );

  expect({
    ended,
    failed: ledger.failed,
    download: ledger.download,
  }).toStrictEqual({
    ended: [],
    failed: false,
    download: null,
  });
});

it("removes the download indicator once the cached model starts preparing", () => {
  const ledger = new JobLedger();
  const running = job({
    id: 5,
    model: "s-stream4",
    stage: "downloading",
    received_bytes: 10,
    total_bytes: 100,
  });
  ledger.update(models(catalogue(), [running]));
  const downloading = ledger.download;

  const failures = ledger.update(
    models(catalogue(["s-stream4"]), [
      job({ id: 5, model: "s-stream4", stage: "preparing" }),
    ]),
  );

  expect({ downloading, preparing: ledger.download, failures }).toStrictEqual({
    downloading: { model: "s-stream4", fraction: 0.1 },
    preparing: null,
    failures: [],
  });
});
