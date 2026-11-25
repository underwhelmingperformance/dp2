// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: {
      "gi://Gio": `${import.meta.dirname}/tests/stubs/gio.ts`,
      "gi://GLib": `${import.meta.dirname}/tests/stubs/glib.ts`,
      "resource:///org/gnome/shell/extensions/extension.js": `${import.meta.dirname}/tests/stubs/extension.ts`,
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
  },
});
