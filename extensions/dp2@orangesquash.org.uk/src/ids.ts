// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import { type EffectId, effectId } from "./generated/wire.js";

/** The id of No Effect, which the extension selects to turn effects off. */
export const PASSTHROUGH: EffectId = effectId.decode(
  "passthrough",
  "PASSTHROUGH",
);
