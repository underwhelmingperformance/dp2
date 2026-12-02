// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type {
  EffectInfo,
  PreviewFrameInfo,
  Replies,
  SourceDeviceInfo,
  StatusSnapshot,
} from "./generated/wire.js";

/** The models, unfinished jobs and download policy from `WatchModels`. */
export type ModelsState = Replies["WatchModels"];

/** Whether the daemon's systemd unit runs, once its state is known. */
export type Presence = "unknown" | "running" | "starting" | "stopped";

/** Something that the daemon or its systemd unit reported. */
export type DaemonEvent =
  | { kind: "started" }
  | { kind: "starting" }
  | { kind: "stopped" }
  | { kind: "effects"; effects: EffectInfo[] }
  | { kind: "status"; status: StatusSnapshot }
  | { kind: "models"; models: ModelsState }
  | { kind: "sources"; sources: SourceDeviceInfo[] }
  | { kind: "preview"; frame: PreviewFrameInfo | null };

/** Everything that the extension shows, as the daemon last reported it. */
export interface DaemonState {
  readonly presence: Presence;
  readonly effects: readonly EffectInfo[];
  readonly status: StatusSnapshot | null;
  readonly models: ModelsState | null;
  readonly sources: readonly SourceDeviceInfo[];
  readonly preview: PreviewFrameInfo | null;
}

export const INITIAL_STATE: DaemonState = {
  presence: "unknown",
  effects: [],
  status: null,
  models: null,
  sources: [],
  preview: null,
};

/**
 * Returns `state` with `event` applied. When the daemon stops or starts
 * again, everything that it reported is cleared, because it reports
 * everything again once it runs.
 */
export function applyEvent(
  state: DaemonState,
  event: DaemonEvent,
): DaemonState {
  switch (event.kind) {
    case "started":
      return { ...state, presence: "running" };
    case "starting":
      return { ...INITIAL_STATE, presence: "starting" };
    case "stopped":
      return { ...INITIAL_STATE, presence: "stopped" };
    case "effects":
      return { ...state, effects: event.effects };
    case "status":
      return { ...state, status: event.status };
    case "models":
      return { ...state, models: event.models };
    case "sources":
      return { ...state, sources: event.sources };
    case "preview":
      return { ...state, preview: event.frame };
  }
}
