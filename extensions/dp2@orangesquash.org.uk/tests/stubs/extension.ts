// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/** Stand-in for the Shell's `extension.js`: the tests run untranslated. */
export function gettext(text: string): string {
  return text;
}
