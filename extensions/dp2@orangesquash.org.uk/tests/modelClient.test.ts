// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { catalogFrom } from "../src/modelClient.js";
import type { DownloadPolicy } from "../src/types.js";
import { catalog } from "./fixtures.js";

describe("catalogFrom", () => {
  it.each<[DownloadPolicy, boolean]>([
    ["allowed", true],
    ["off", false],
    ["locked", false],
  ])("reads downloads %s as enabled=%s", (downloads, enabled) => {
    expect(catalogFrom({ models: [], downloads })).toEqual(
      catalog([], enabled),
    );
  });
});
