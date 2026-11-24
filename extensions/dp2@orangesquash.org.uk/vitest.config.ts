// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: {
      "gi://GLib": `${import.meta.dirname}/tests/stubs/glib.ts`,
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
  },
});
