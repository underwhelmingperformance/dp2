// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import type Cogl from "gi://Cogl";
import GObject from "gi://GObject";

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";
import * as QuickSettings from "resource:///org/gnome/shell/ui/quickSettings.js";

import type { EffectId, ModelId, PreviewFrameInfo } from "./generated/wire.js";
import { ICON } from "./icon.js";
import { PreviewMenuItem } from "./preview.js";
import { SetupItem } from "./setupItem.js";
import type { PerformanceAction, PerformanceWarning } from "./performance.js";
import { groupText, subtitleText } from "./text.js";
import type { MenuBody, ToggleView } from "./views.js";
import { WarningItem } from "./warningItem.js";

const SETTINGS_DESKTOP_FILE = "uk.org.orangesquash.dp2.Settings.desktop";

/** What the toggle and its menu ask for. */
export interface ToggleHandlers {
  setCamera(on: boolean): void;
  selectEffect(id: EffectId): void;
  download(model: ModelId): void;
  chooseModel(): void;
  warningAction(action: PerformanceAction): void;
}

/**
 * The Depth Camera toggle in Quick Settings. It is checked while the camera
 * is on, and its menu has the live preview, the performance warning, the
 * guided setup or the effects, and a link to the settings.
 */
export const DepthCameraToggle = GObject.registerClass(
  class DepthCameraToggle extends QuickSettings.QuickMenuToggle {
    private handlers!: ToggleHandlers;
    private previewItem!: InstanceType<typeof PreviewMenuItem>;
    private warning!: InstanceType<typeof WarningItem>;
    private setup!: InstanceType<typeof SetupItem>;
    private effects!: PopupMenu.PopupMenuSection;
    private shownBody!: string;

    override _init(): void {
      super._init({
        title: _("Depth Camera"),
        iconName: ICON,
        toggleMode: false,
        menuButtonAccessibleName: _("Open Depth Camera menu"),
      });
      this.handlers = {
        setCamera: () => {},
        selectEffect: () => {},
        download: () => {},
        chooseModel: () => {},
        warningAction: () => {},
      };
      this.shownBody = "";
      this.menu.setHeader(ICON, _("Depth Camera"));
      this.previewItem = new PreviewMenuItem();
      this.warning = new WarningItem();
      this.warning.setHandler((action) => this.handlers.warningAction(action));
      this.setup = new SetupItem();
      this.setup.chooser.connect("clicked", () => this.handlers.chooseModel());
      this.effects = new PopupMenu.PopupMenuSection();
      this.menu.addMenuItem(this.previewItem);
      this.menu.addMenuItem(this.warning);
      this.menu.addMenuItem(this.setup);
      this.menu.addMenuItem(this.effects);
      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
      this.menu.addSettingsAction(
        _("Depth Camera Settings"),
        SETTINGS_DESKTOP_FILE,
      );
      this.connect("clicked", () => this.handlers.setCamera(!this.checked));
    }

    setHandlers(handlers: ToggleHandlers): void {
      this.handlers = handlers;
    }

    render(
      toggle: ToggleView,
      body: MenuBody | null,
      warning: PerformanceWarning | null,
    ): void {
      this.checked = toggle.checked;
      this.subtitle = subtitleText(toggle.subtitle);
      this.menu.setHeader(ICON, _("Depth Camera"), this.subtitle);
      this.warning.render(warning);
      this.setup.visible = body?.kind === "setup";
      if (body?.kind === "setup") {
        this.setup.render(body, (model) => this.handlers.download(model));
      }
      this.showEffects(body?.kind === "effects" ? body : null);
    }

    showTexture(texture: Cogl.Texture | null): void {
      this.previewItem.updateTexture(texture);
    }

    /** Shows that the active effect's model is loading, beside the preview. */
    showLoading(loading: boolean): void {
      this.previewItem.setLoading(loading);
    }

    showFrame(frame: PreviewFrameInfo | null, placeholder: string): void {
      if (frame === null) {
        this.previewItem.showPlaceholder(placeholder);
      } else {
        this.previewItem.updateFrame(frame);
      }
    }

    /** Rebuilds the effect list when the effects or the active effect change. */
    private showEffects(
      body: Extract<MenuBody, { kind: "effects" }> | null,
    ): void {
      const key = JSON.stringify(body);
      if (key === this.shownBody) {
        return;
      }
      this.shownBody = key;
      this.effects.removeAll();
      if (body === null) {
        return;
      }
      for (const view of body.groups) {
        const title = groupText(view.group);
        if (title !== null) {
          this.effects.addMenuItem(new PopupMenu.PopupSeparatorMenuItem(title));
        }
        for (const effect of view.effects) {
          const item = new PopupMenu.PopupMenuItem(_(effect.name));
          item.setOrnament(
            effect.id === body.active
              ? PopupMenu.Ornament.DOT
              : PopupMenu.Ornament.NO_DOT,
          );
          item.setSensitive(body.depthAvailable || !effect.requires_depth);
          item.connect("activate", () => this.handlers.selectEffect(effect.id));
          this.effects.addMenuItem(item);
        }
      }
    }
  },
);
