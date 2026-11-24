// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GLib from "gi://GLib";
import GObject from "gi://GObject";
import St from "gi://St";

import * as PanelMenu from "resource:///org/gnome/shell/ui/panelMenu.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import {
  buildFooterItem,
  buildModelRow,
  populateEffectOptions,
} from "./controls.js";
import {
  chooseVideoWithZenity,
  populateEffectMenu,
  populateSourceMenu,
} from "./menus.js";
import { PreviewMenuItem } from "./preview.js";
import {
  formatPreviewCaption,
  type EffectInfo,
  type EffectSettings,
  type ModelInfo,
  type SourceDeviceInfo,
  type StatusSnapshot,
} from "./types.js";
import { Dp2VarlinkClient } from "./varlink.js";

const PREVIEW_INTERVAL_MS = 250;

function logFailure(label: string): (err: unknown) => void {
  return (err: unknown) => logError(err, `dp2 ${label} failed`);
}

export const Dp2Indicator = GObject.registerClass(
  class Dp2Indicator extends PanelMenu.Button {
    private extensionPath!: string;
    private client!: Dp2VarlinkClient;
    private previewTimerId!: number;
    private refreshInFlight!: boolean;
    private lastSources!: SourceDeviceInfo[];

    lastPreviewSeq!: number;
    effectMenu!: PopupMenu.PopupSubMenuMenuItem;
    sourceMenu!: PopupMenu.PopupSubMenuMenuItem;

    private previewItem!: InstanceType<typeof PreviewMenuItem>;
    private modelSection!: PopupMenu.PopupMenuSection;
    private optionsSection!: PopupMenu.PopupMenuSection;

    override _init(): void {
      super._init(0.5, "Depth Pro 2 Camera", false);

      this.extensionPath = "";
      this.client = new Dp2VarlinkClient();
      this.previewTimerId = 0;
      this.refreshInFlight = false;
      this.lastSources = [];
      this.lastPreviewSeq = -1;

      const panelBox = new St.BoxLayout({
        style_class: "panel-status-menu-box dp2-panel-box",
      });
      panelBox.add_child(
        new St.Icon({
          icon_name: "camera-video-symbolic",
          style_class: "system-status-icon",
        }),
      );
      this.add_child(panelBox);
      this.buildMenu();

      this.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (isOpen) {
          this.refresh().catch((err) => logError(err, "dp2 refresh failed"));
          this.startPreviewPolling();
        } else {
          this.stopPreviewPolling();
        }
      });
    }

    setExtensionPath(extensionPath: string): void {
      this.extensionPath = extensionPath;
    }

    private buildMenu(): void {
      this.menu.box.add_style_class_name("dp2-menu");
      this.previewItem = new PreviewMenuItem();
      this.menu.addMenuItem(this.previewItem);

      this.modelSection = new PopupMenu.PopupMenuSection();
      this.menu.addMenuItem(this.modelSection);
      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

      this.effectMenu = new PopupMenu.PopupSubMenuMenuItem("Effect", true);
      this.effectMenu.icon.icon_name = "preferences-color-symbolic";
      this.menu.addMenuItem(this.effectMenu);

      this.optionsSection = new PopupMenu.PopupMenuSection();
      this.menu.addMenuItem(this.optionsSection);

      this.sourceMenu = new PopupMenu.PopupSubMenuMenuItem(
        "Input Source",
        true,
      );
      this.sourceMenu.icon.icon_name = "camera-web-symbolic";
      this.menu.addMenuItem(this.sourceMenu);

      this.effectMenu.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (isOpen && this.sourceMenu.menu.isOpen) {
          this.sourceMenu.menu.close(true);
        }
      });
      this.sourceMenu.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (isOpen && this.effectMenu.menu.isOpen) {
          this.effectMenu.menu.close(true);
        }
      });

      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
      this.menu.addMenuItem(
        buildFooterItem(
          () => {
            this.client
              .resetDepthState()
              .catch((err) => logError(err, "dp2 reset depth failed"));
          },
          () => {
            this.stopService().catch((err) =>
              logError(err, "dp2 shutdown failed"),
            );
          },
        ),
      );
    }

    private async stopService(): Promise<void> {
      await this.client.shutdown();
      this.previewItem.showPlaceholder("Service stopped");
      this.previewItem.setCaption("Open menu to reconnect");
    }

    async refresh(): Promise<void> {
      if (this.refreshInFlight) {
        return;
      }
      this.refreshInFlight = true;

      try {
        const [status, effects, sources, models] = await Promise.all([
          this.client.getStatus(),
          this.client.listEffects(),
          this.client.listSources(),
          this.client.listModels(),
        ]);

        this.applySnapshot(status, effects, sources, models);
        await this.pollPreviewOnce();
      } catch (err) {
        this.previewItem.showPlaceholder("dp2 service unavailable");
        const message = err instanceof Error ? err.message : String(err);
        this.previewItem.setCaption(message);
      } finally {
        this.refreshInFlight = false;
      }
    }

    private applySnapshot(
      status: StatusSnapshot,
      effects: readonly EffectInfo[],
      sources: SourceDeviceInfo[],
      models: readonly ModelInfo[],
    ): void {
      this.lastSources = sources;
      this.previewItem.setCaption(formatPreviewCaption(status, sources));
      this.rebuildModels(models, status.active_model ?? null);

      populateEffectMenu(
        this.effectMenu,
        effects,
        status.active_effect,
        (id) => void this.selectEffect(id).catch(logFailure("setEffect")),
      );
      populateEffectOptions(
        this.optionsSection,
        status.active_effect,
        (next) => void this.applyEffect(next).catch(logFailure("option")),
      );
      populateSourceMenu(
        this.sourceMenu,
        sources,
        status.source_name,
        (name) => void this.selectSource(name).catch(logFailure("setSource")),
        () => void this.chooseVideoFile().catch(logFailure("choose video")),
      );
    }

    private rebuildModels(
      models: readonly ModelInfo[],
      activeModelId: string | null,
    ): void {
      this.modelSection.removeAll();
      if (models.length === 0) {
        return;
      }
      this.modelSection.addMenuItem(
        buildModelRow(this.extensionPath, models, activeModelId, (id) => {
          this.selectModel(id).catch((err) =>
            logError(err, "dp2 setModel failed"),
          );
        }),
      );
    }

    private async applyEffect(effectSettings: EffectSettings): Promise<void> {
      await this.client.setEffect(effectSettings);
      await this.refresh();
    }

    async selectEffect(
      id: string,
      extra: Partial<EffectSettings> = {},
    ): Promise<void> {
      await this.applyEffect({ id, ...extra });
    }

    async selectSource(name: string): Promise<void> {
      await this.client.setSource(name);
      await this.refresh();
    }

    async selectModel(id: string): Promise<void> {
      await this.client.setModel(id);
      await this.refresh();
    }

    async importVideoPath(path: string): Promise<void> {
      await this.client.importVideo(path, true);
      await this.refresh();
    }

    private async chooseVideoFile(): Promise<void> {
      const selected = await chooseVideoWithZenity();
      if (selected.length > 0) {
        await this.importVideoPath(selected);
      }
    }

    private startPreviewPolling(): void {
      this.stopPreviewPolling();
      this.previewTimerId = GLib.timeout_add(
        GLib.PRIORITY_DEFAULT,
        PREVIEW_INTERVAL_MS,
        () => {
          this.pollPreviewOnce().catch(() => {
            // Keep polling quietly while the daemon restarts or switches sources.
          });
          return GLib.SOURCE_CONTINUE;
        },
      );
    }

    private stopPreviewPolling(): void {
      if (this.previewTimerId !== 0) {
        GLib.source_remove(this.previewTimerId);
        this.previewTimerId = 0;
      }
    }

    async pollPreviewOnce(): Promise<void> {
      const frame = await this.client.getPreview(288);
      if (!frame) {
        return;
      }

      if (frame.sequence !== this.lastPreviewSeq) {
        this.lastPreviewSeq = frame.sequence;
        this.previewItem.updateFrame(frame);
      }

      const status = await this.client.getStatus();
      this.previewItem.setCaption(
        formatPreviewCaption(status, this.lastSources),
      );
    }

    override destroy(): void {
      this.stopPreviewPolling();
      super.destroy();
    }
  },
);
