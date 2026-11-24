// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import GLib from "gi://GLib";
import GObject from "gi://GObject";

import * as PanelMenu from "resource:///org/gnome/shell/ui/panelMenu.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { populateEffectOptions } from "./controls.js";
import {
  addActionMenuItems,
  buildPanelIconBox,
  chooseVideoWithZenity,
  createSubMenu,
  populateEffectMenu,
  populateModelMenu,
  populateSourceMenu,
} from "./menus.js";
import { PreviewMenuItem } from "./preview.js";
import {
  formatPreviewCaption,
  type DaemonSnapshot,
  type EffectSettings,
  type SourceDeviceInfo,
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
    private refreshPending!: boolean;
    private lastSources!: SourceDeviceInfo[];
    private dynamicSubMenus!: PopupMenu.PopupSubMenuMenuItem[];

    lastPreviewSeq!: number;
    effectMenu!: PopupMenu.PopupSubMenuMenuItem;
    modelMenu!: PopupMenu.PopupSubMenuMenuItem;
    sourceMenu!: PopupMenu.PopupSubMenuMenuItem;

    private previewItem!: InstanceType<typeof PreviewMenuItem>;
    private optionsSection!: PopupMenu.PopupMenuSection;

    override _init(): void {
      super._init(0.5, "Depth Pro 2 Camera", false);

      this.extensionPath = "";
      this.client = new Dp2VarlinkClient();
      this.previewTimerId = 0;
      this.refreshInFlight = false;
      this.refreshPending = false;
      this.lastSources = [];
      this.dynamicSubMenus = [];
      this.lastPreviewSeq = -1;

      this.add_child(buildPanelIconBox());
      this.buildMenu();

      this.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (isOpen) {
          this.refresh().catch(logFailure("refresh"));
          this.startPreviewPolling();
        } else {
          this.stopPreviewPolling();
        }
      });
    }

    setExtensionPath(path: string): void {
      this.extensionPath = path;
    }

    private allSubMenus(): PopupMenu.PopupSubMenuMenuItem[] {
      return [
        this.effectMenu,
        ...this.dynamicSubMenus,
        this.modelMenu,
        this.sourceMenu,
      ];
    }

    private wireAccordion(subMenu: PopupMenu.PopupSubMenuMenuItem): void {
      subMenu.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (!isOpen) {
          return;
        }
        for (const other of this.allSubMenus()) {
          if (other !== subMenu && other.menu.isOpen) {
            other.menu.close(true);
          }
        }
      });
    }

    private addManagedSubMenu(
      title: string,
      iconName: string,
    ): PopupMenu.PopupSubMenuMenuItem {
      const item = createSubMenu(title, iconName);
      this.wireAccordion(item);
      this.menu.addMenuItem(item);
      return item;
    }

    private buildMenu(): void {
      this.menu.box.add_style_class_name("dp2-menu");

      this.previewItem = new PreviewMenuItem();
      this.menu.addMenuItem(this.previewItem);
      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

      this.effectMenu = this.addManagedSubMenu(
        "Effect",
        "preferences-color-symbolic",
      );
      this.optionsSection = new PopupMenu.PopupMenuSection();
      this.menu.addMenuItem(this.optionsSection);
      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

      this.modelMenu = this.addManagedSubMenu(
        "Model",
        "applications-science-symbolic",
      );
      this.sourceMenu = this.addManagedSubMenu(
        "Input Source",
        "camera-web-symbolic",
      );
      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
      addActionMenuItems(
        this.menu,
        () => void this.client.resetDepthState().catch(logFailure("reset")),
        () => void this.stopService().catch(logFailure("shutdown")),
      );
    }

    private async stopService(): Promise<void> {
      await this.client.shutdown();
      this.previewItem.showPlaceholder("Service stopped");
      this.previewItem.setCaption("Open menu to reconnect");
    }

    async refresh(): Promise<void> {
      if (this.refreshInFlight) {
        this.refreshPending = true;
        return;
      }
      this.refreshInFlight = true;

      try {
        do {
          this.refreshPending = false;
          const snapshot = await this.client.fetchSnapshot();
          this.applySnapshot(snapshot);
          await this.pollPreviewOnce();
        } while (this.refreshPending);
      } catch (err) {
        this.previewItem.showPlaceholder("dp2 service unavailable");
        const message = err instanceof Error ? err.message : String(err);
        this.previewItem.setCaption(message);
      } finally {
        this.refreshInFlight = false;
      }
    }

    private applySnapshot(snapshot: DaemonSnapshot): void {
      const { status, effects, sources, models } = snapshot;
      this.lastSources = sources;
      this.dynamicSubMenus = [];
      this.previewItem.setCaption(formatPreviewCaption(status, sources));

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
        (subMenu) => {
          this.dynamicSubMenus.push(subMenu);
          this.wireAccordion(subMenu);
        },
      );
      populateModelMenu(
        this.modelMenu,
        this.extensionPath,
        models,
        status.active_model ?? null,
        (id) => void this.selectModel(id).catch(logFailure("setModel")),
        () => void this.refreshModels().catch(logFailure("refreshModels")),
      );
      populateSourceMenu(
        this.sourceMenu,
        sources,
        status.source_name,
        (name) => void this.selectSource(name).catch(logFailure("setSource")),
        () => void this.chooseVideoFile().catch(logFailure("choose video")),
      );
    }

    private async runAndRefresh(op: () => Promise<unknown>): Promise<void> {
      await op();
      await this.refresh();
    }

    private applyEffect(effectSettings: EffectSettings): Promise<void> {
      return this.runAndRefresh(() => this.client.setEffect(effectSettings));
    }

    selectEffect(
      id: string,
      extra: Partial<EffectSettings> = {},
    ): Promise<void> {
      return this.applyEffect({ id, ...extra });
    }

    selectSource(name: string): Promise<void> {
      return this.runAndRefresh(() => this.client.setSource(name));
    }

    selectModel(id: string): Promise<void> {
      return this.runAndRefresh(() => this.client.setModel(id));
    }

    refreshModels(): Promise<void> {
      return this.runAndRefresh(() => this.client.refreshModels());
    }

    importVideoPath(path: string): Promise<void> {
      return this.runAndRefresh(() => this.client.importVideo(path, true));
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
