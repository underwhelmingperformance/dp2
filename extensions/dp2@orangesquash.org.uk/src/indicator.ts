// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GObject from "gi://GObject";

import * as PanelMenu from "resource:///org/gnome/shell/ui/panelMenu.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { EffectMenuController } from "./effectMenu.js";
import {
  buildIndicatorMenu,
  buildPanelIconBox,
  chooseVideoWithZenity,
  populateSourceMenu,
} from "./menus.js";
import type { ModelMenuController } from "./models.js";
import { createModelMenuController } from "./modelView.js";
import { Poller } from "./poller.js";
import type { PreviewMenuItem } from "./preview.js";
import { formatPreviewCaption } from "./format.js";
import {
  type DaemonSnapshot,
  type EffectSettings,
  type SourceDeviceInfo,
  type StatusSnapshot,
} from "./types.js";
import { Dp2VarlinkClient } from "./varlink.js";
import { DaemonWatcher } from "./watch.js";

const PREVIEW_INTERVAL_MS = 250;

/** The parts of a status that the menus list. */
function menuKey(status: StatusSnapshot): string {
  return JSON.stringify([
    status.active_effect,
    status.state,
    status.active_model ?? null,
    status.source_name,
  ]);
}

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
    private cameraSwitch!: PopupMenu.PopupSwitchMenuItem;
    private watcher!: DaemonWatcher;
    private lastMenuKey!: string;
    private effects!: EffectMenuController;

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
      this.lastPreviewSeq = -1;
      this.lastMenuKey = "";

      this.add_child(buildPanelIconBox());
      this.buildMenu();
      // Jobs started before the screen was locked may have ended meanwhile.
      if (this.models.hasStartedJobs()) {
        this.refresh().catch(this.logFailure("refresh"));
      }
      this.watcher = new DaemonWatcher([
        (cancellable) =>
          this.client.watchStatus(
            (status) => this.applyStatus(status),
            cancellable,
          ),
        (cancellable) => this.models.watch(cancellable),
      ]);

      this.menu.connect("open-state-changed", (_menu, isOpen) => {
        if (isOpen) {
          this.refresh().catch(this.logFailure("refresh"));
          this.previewPoller.start();
          this.watcher.start();
        } else {
          this.previewPoller.stop();
          this.watcher.stop();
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

    private buildMenu(): void {
      const items = buildIndicatorMenu(
        this.menu,
        (on) => void this.setCameraOn(on).catch(this.logFailure("camera")),
        () =>
          void this.client
            .resetDepthState(this.cancellable)
            .catch(this.logFailure("reset")),
      );
      ({
        previewItem: this.previewItem,
        effectMenu: this.effectMenu,
        optionsSection: this.optionsSection,
        modelMenu: this.modelMenu,
        sourceMenu: this.sourceMenu,
        cameraSwitch: this.cameraSwitch,
      } = items);
      this.effects = new EffectMenuController(
        this.effectMenu,
        this.optionsSection,
        {
          select: (id) =>
            void this.selectEffect(id).catch(this.logFailure("setEffect")),
          apply: (next) =>
            void this.applyEffect(next).catch(this.logFailure("option")),
        },
      );
      this.models = createModelMenuController(
        this.modelMenu,
        () => this.extensionPath,
        {
          client: this.client.models,
          cancellable: this.cancellable,
          refresh: () => this.refresh(),
          jobsChanged: (jobs) => this.effects.jobsChanged(jobs),
        },
      );
    }

    private setCameraOn(on: boolean): Promise<void> {
      return this.runAndRefresh(() =>
        on
          ? this.client.start(this.cancellable)
          : this.client.stop(this.cancellable),
      );
    }

    /** Shows whether the camera is stopped in the switch and the preview. */
    private showCameraState(status: StatusSnapshot): void {
      const stopped = status.state === "stopped";
      this.cameraSwitch.setToggleState(!stopped);
      if (stopped) {
        this.lastPreviewSeq = -1;
        this.previewItem.showPlaceholder("Camera stopped");
      }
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
      const { status, effects, sources, catalog, jobs } = snapshot;
      this.lastSources = sources;
      this.lastMenuKey = menuKey(status);
      this.showCameraState(status);
      this.previewItem.setCaption(formatPreviewCaption(status, sources));

      this.effects.show(status, effects, jobs);
      this.models.update(catalog, jobs, status.active_model ?? null);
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
    }

    /**
     * Shows a status from the status stream. A change to what the menus list
     * reloads the whole snapshot.
     */
    private applyStatus(status: StatusSnapshot): void {
      this.showCameraState(status);
      this.models.setActiveModel(status.active_model ?? null);
      this.previewItem.setCaption(
        formatPreviewCaption(status, this.lastSources),
      );
      if (menuKey(status) !== this.lastMenuKey) {
        this.refresh().catch(this.logFailure("refresh"));
      }
    }

    override destroy(): void {
      this.previewPoller.stop();
      this.watcher.stop();
      this.cancellable.cancel();
      super.destroy();
    }
  },
);
