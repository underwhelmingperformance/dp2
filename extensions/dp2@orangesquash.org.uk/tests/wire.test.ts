// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { dp2ErrorFrom } from "../src/dp2Error.js";
import { METHODS } from "../src/generated/wire.js";
import { InvalidJobError, jobFrom } from "../src/jobs.js";
import { ReplyShapeError } from "../src/schema.js";

const job = {
  id: 7,
  kind: "download_model",
  model: "s-stream4",
  state: "running",
  received_bytes: 10,
  total_bytes: 100,
  refresh_results: [],
};

/** Returns what `run` throws. */
function thrown(run: () => unknown): unknown {
  try {
    run();
  } catch (err) {
    return err;
  }
  return null;
}

describe("jobs", () => {
  it("decodes a job and converts it to its phase", () => {
    const { job: decoded } = METHODS.GetJob.decode({ job }, "GetJob");

    expect(jobFrom(decoded)).toStrictEqual({
      id: 7,
      kind: "download_model",
      model: "s-stream4",
      phase: { state: "running", progress: { received: 10, total: 100 } },
    });
  });

  it.each([
    ["a download without a model", { ...job, model: null }, "model"],
    [
      "a finished job without a result",
      { ...job, state: "finished" },
      "result",
    ],
  ])("rejects %s", (_, raw, missing) => {
    const { job: decoded } = METHODS.GetJob.decode({ job: raw }, "GetJob");

    const error = thrown(() => jobFrom(decoded));

    expect(error).toBeInstanceOf(InvalidJobError);
    expect(
      error instanceof InvalidJobError && {
        job: error.job,
        missing: error.missing,
      },
    ).toStrictEqual({ job: 7, missing });
  });
});

describe("reply shapes", () => {
  it("reports where a reply has the wrong shape and what it expected", () => {
    const error = thrown(() =>
      METHODS.GetJob.decode({ job: { ...job, state: "paused" } }, "GetJob"),
    );

    expect(error).toBeInstanceOf(ReplyShapeError);
    expect(
      error instanceof ReplyShapeError && {
        path: error.path,
        expected: error.expected,
      },
    ).toStrictEqual({
      path: "GetJob.job.state",
      expected: {
        kind: "enum",
        name: "JobState",
        values: ["waiting", "running", "finished"],
      },
    });
  });
});

describe("error replies", () => {
  it.each([
    [
      "uk.org.orangesquash.dp2.ModelNotFound",
      { id: "huge" },
      { name: "ModelNotFound", parameters: { id: "huge" } },
    ],
    [
      "uk.org.orangesquash.dp2.DownloadsLocked",
      undefined,
      { name: "DownloadsLocked", parameters: {} },
    ],
    [
      "org.varlink.service.MethodNotFound",
      { method: "Frobnicate" },
      { name: "Unknown", error: "org.varlink.service.MethodNotFound" },
    ],
  ])("decodes %s", (error, parameters, expected) => {
    expect(dp2ErrorFrom(error, parameters)).toStrictEqual(expected);
  });
});
