// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import {
  modelDisplayLabel,
  modelIconName,
  modelStatusSuffix,
} from "./modelText.js";
import type { ModelCatalogInfo, ModelJob } from "./types.js";

/** One model in the Model submenu. */
export interface ModelRow {
  id: string;
  label: string;
  iconName: string;
  active: boolean;
  /** Whether the model can be selected. */
  sensitive: boolean;
}

/** A menu item that cancels an unfinished job. */
export interface CancelRow {
  jobId: number;
  label: string;
}

/** A menu item that removes a downloaded model. */
export interface RemoveRow {
  id: string;
  label: string;
}

/** Everything that the Model submenu shows. */
export interface ModelMenuState {
  /** The submenu's own label. */
  title: string;
  /** The icon of the active model, or null when no model is active. */
  activeIconName: string | null;
  rows: ModelRow[];
  cancels: CancelRow[];
  removals: RemoveRow[];
  /** Whether the cache can be refreshed. */
  refreshSensitive: boolean;
  /** An explanation shown above the models, or null. */
  notice: string | null;
}

/** Draws the Model submenu. */
export interface ModelMenuView {
  render(state: ModelMenuState): void;
}

/** What the user can do in the Model submenu. */
export interface ModelMenuActions {
  select(id: string): void;
  cancel(jobId: number): void;
  remove(id: string): void;
  refresh(): void;
}

/**
 * Given the daemon's model catalogue and unfinished jobs, returns what the
 * Model submenu shows. When downloads are disabled, models that are not on
 * disk and the refresh item cannot be used.
 */
export function modelMenuState(
  catalog: ModelCatalogInfo,
  jobs: readonly ModelJob[],
  activeModelId: string | null,
): ModelMenuState {
  const { models, downloads_enabled: downloadsEnabled } = catalog;
  const active = models.find((model) => model.id === activeModelId);
  const cancels = jobs.map((job) => {
    const target = models.find((model) => model.id === job.model);
    return {
      jobId: job.id,
      label:
        job.kind === "refresh_models"
          ? "Cancel Refresh"
          : `Cancel ${target ? modelDisplayLabel(target) : (job.model ?? "Model Switch")}`,
    };
  });
  return {
    title: active ? `Model: ${modelDisplayLabel(active)}` : "Model",
    activeIconName: active ? modelIconName(active) : null,
    rows: models.map((model) => ({
      id: model.id,
      label: `${modelDisplayLabel(model)}${modelStatusSuffix(model, jobs, downloadsEnabled)}`,
      iconName: modelIconName(model),
      active: model.id === activeModelId,
      sensitive: downloadsEnabled || model.state === "local",
    })),
    cancels,
    removals: models
      .filter((model) => model.removable)
      .map((model) => ({
        id: model.id,
        label: `Remove ${modelDisplayLabel(model)} Download`,
      })),
    refreshSensitive: downloadsEnabled,
    notice: downloadsEnabled
      ? null
      : "Downloads are disabled (--no-auto-download)",
  };
}
