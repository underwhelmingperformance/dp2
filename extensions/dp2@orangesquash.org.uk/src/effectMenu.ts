// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { populateEffectOptions } from "./controls.js";
import { populateEffectMenu } from "./menus.js";
import {
  effectWaitNote,
  type EffectInfo,
  type EffectSettings,
  type ModelJob,
  type StatusSnapshot,
} from "./types.js";

/** What the user can do in the Effect submenu and the effect's options. */
export interface EffectMenuActions {
  select(id: string): void;
  apply(settings: EffectSettings): void;
}

/**
 * Keeps the Effect submenu and the active effect's options in step with the
 * daemon.
 */
export class EffectMenuController {
  private readonly effectMenu: PopupMenu.PopupSubMenuMenuItem;
  private readonly optionsSection: PopupMenu.PopupMenuSection;
  private readonly actions: EffectMenuActions;
  private shown: { status: StatusSnapshot; effects: EffectInfo[] } | null;
  private waitNote: string | null;

  constructor(
    effectMenu: PopupMenu.PopupSubMenuMenuItem,
    optionsSection: PopupMenu.PopupMenuSection,
    actions: EffectMenuActions,
  ) {
    this.effectMenu = effectMenu;
    this.optionsSection = optionsSection;
    this.actions = actions;
    this.shown = null;
    this.waitNote = null;
  }

  /** Draws the submenu and the options for a snapshot of the daemon. */
  show(
    status: StatusSnapshot,
    effects: EffectInfo[],
    jobs: readonly ModelJob[],
  ): void {
    this.shown = { status, effects };
    this.draw(effectWaitNote(status, jobs));
    populateEffectOptions(
      this.optionsSection,
      status.active_effect,
      effects.find((effect) => effect.id === status.active_effect.id),
      (next) => this.actions.apply(next),
    );
  }

  /**
   * Redraws the submenu if its label's note changes, because the note says
   * whether a model is being loaded.
   */
  jobsChanged(jobs: readonly ModelJob[]): void {
    if (!this.shown) {
      return;
    }
    const waitNote = effectWaitNote(this.shown.status, jobs);
    if (waitNote !== this.waitNote) {
      this.draw(waitNote);
    }
  }

  private draw(waitNote: string | null): void {
    if (!this.shown) {
      return;
    }
    const { status, effects } = this.shown;
    this.waitNote = waitNote;
    populateEffectMenu(
      this.effectMenu,
      effects,
      {
        active: status.active_effect,
        waitNote,
        modelLoaded: Boolean(status.active_model),
      },
      (id) => this.actions.select(id),
    );
  }
}
