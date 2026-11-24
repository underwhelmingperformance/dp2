// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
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
  populateSourceMenu,
} from "./menus.js";
import { ModelMenuController } from "./models.js";
import { Poller } from "./poller.js";
import { PreviewMenuItem } from "./preview.js";
import {
  formatPreviewCaption,
  type DaemonSnapshot,
  type EffectSettings,
  type SourceDeviceInfo,
} from "./types.js";
import { Dp2VarlinkClient } from "./varlink.js";

const PREVIEW_INTERVAL_MS = 250;

export const Dp2Indicator = GObject.registerClass(
  class Dp2Indicator extends PanelMenu.Button {
    private extensionPath!: string;
    private client!: Dp2VarlinkClient;
    private cancellable!: Gio.Cancellable;
    private previewPoller!: Poller;
    private refreshInFlight!: boolean;
    private refreshPending!: boolean;
    private lastSources!: SourceDeviceInfo[];
    private models!: ModelMenuController;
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
      this.cancellable = new Gio.Cancellable();
      this.previewPoller = new Poller(PREVIEW_INTERVAL_MS, () =>
        this.pollPreviewOnce(),
      );
      this.refreshInFlight = false;
      this.refreshPending = false;
      this.lastSources = [];
      this.dynamicSubMenus = [];
      this.lastPreviewSeq = -1;

      this.add_child(buildPanelIconBox());
      this.buildMenu();

      this.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (isOpen) {
          this.refresh().catch(this.logFailure("refresh"));
          this.previewPoller.start();
        } else {
          this.previewPoller.stop();
        }
      });
    }

    setExtensionPath(path: string): void {
      this.extensionPath = path;
    }

    /**
     * Returns a rejection handler that logs `label` failures, except those
     * caused by cancelling outstanding calls when the indicator is destroyed.
     */
    private logFailure(label: string): (err: unknown) => void {
      return (err: unknown) => {
        if (this.cancellable.is_cancelled()) {
          return;
        }
        logError(err, `dp2 ${label} failed`);
      };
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
      this.models = new ModelMenuController(this.modelMenu, {
        client: this.client,
        cancellable: this.cancellable,
        extensionPath: () => this.extensionPath,
        logFailure: (label) => this.logFailure(label),
        refresh: () => this.refresh(),
      });
      this.sourceMenu = this.addManagedSubMenu(
        "Input Source",
        "camera-web-symbolic",
      );
      this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
      addActionMenuItems(
        this.menu,
        () =>
          void this.client
            .resetDepthState(this.cancellable)
            .catch(this.logFailure("reset")),
        () => void this.stopService().catch(this.logFailure("shutdown")),
      );
    }

    private async stopService(): Promise<void> {
      await this.client.shutdown(this.cancellable);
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
          const snapshot = await this.client.fetchSnapshot(this.cancellable);
          this.applySnapshot(snapshot);
          await this.pollPreviewOnce();
        } while (this.refreshPending);
      } catch (err) {
        if (this.cancellable.is_cancelled()) {
          return;
        }
        this.previewItem.showPlaceholder("dp2 service unavailable");
        const message = err instanceof Error ? err.message : String(err);
        this.previewItem.setCaption(message);
      } finally {
        this.refreshInFlight = false;
      }
    }

    private applySnapshot(snapshot: DaemonSnapshot): void {
      const { status, effects, sources, models, jobs } = snapshot;
      this.lastSources = sources;
      this.dynamicSubMenus = [];
      this.previewItem.setCaption(formatPreviewCaption(status, sources));

      populateEffectMenu(
        this.effectMenu,
        effects,
        status.active_effect,
        (id) => void this.selectEffect(id).catch(this.logFailure("setEffect")),
      );
      populateEffectOptions(
        this.optionsSection,
        status.active_effect,
        (next) => void this.applyEffect(next).catch(this.logFailure("option")),
        (subMenu) => {
          this.dynamicSubMenus.push(subMenu);
          this.wireAccordion(subMenu);
        },
      );
      this.models.update(models, jobs, status.active_model ?? null);
      populateSourceMenu(
        this.sourceMenu,
        sources,
        status.source_name,
        (name) =>
          void this.selectSource(name).catch(this.logFailure("setSource")),
        () =>
          void this.chooseVideoFile().catch(this.logFailure("choose video")),
      );
    }

    private async runAndRefresh(op: () => Promise<unknown>): Promise<void> {
      await op();
      await this.refresh();
    }

    private applyEffect(effectSettings: EffectSettings): Promise<void> {
      return this.runAndRefresh(() =>
        this.client.setEffect(effectSettings, this.cancellable),
      );
    }

    selectEffect(
      id: string,
      extra: Partial<EffectSettings> = {},
    ): Promise<void> {
      return this.applyEffect({ id, ...extra });
    }

    selectSource(name: string): Promise<void> {
      return this.runAndRefresh(() =>
        this.client.setSource(name, this.cancellable),
      );
    }

    importVideoPath(path: string): Promise<void> {
      return this.runAndRefresh(() =>
        this.client.importVideo(path, true, this.cancellable),
      );
    }

    private async chooseVideoFile(): Promise<void> {
      const selected = await chooseVideoWithZenity();
      if (selected.length > 0) {
        await this.importVideoPath(selected);
      }
    }

    async pollPreviewOnce(): Promise<void> {
      const frame = await this.client.getPreview(288, this.cancellable);
      if (frame && frame.sequence !== this.lastPreviewSeq) {
        this.lastPreviewSeq = frame.sequence;
        this.previewItem.updateFrame(frame);
      }

      const status = await this.client.getStatus(this.cancellable);
      this.models.setActiveModel(status.active_model ?? null);
      this.previewItem.setCaption(
        formatPreviewCaption(status, this.lastSources),
      );
      await this.models.pollJobs();
    }

    override destroy(): void {
      this.previewPoller.stop();
      this.cancellable.cancel();
      super.destroy();
    }
  },
);
