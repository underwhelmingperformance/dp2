// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GObject from "gi://GObject";

import * as PanelMenu from "resource:///org/gnome/shell/ui/panelMenu.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { EffectMenuController } from "./effectMenu.js";
import { SourceMenuController } from "./sourceMenu.js";
import { buildIndicatorMenu, notifyUser, buildPanelIconBox } from "./menus.js";
import type { ModelMenuController } from "./models.js";
import { createModelMenuController } from "./modelView.js";
import { Poller } from "./poller.js";
import { CameraView } from "./cameraView.js";
import { DaemonLink } from "./daemonLink.js";
import { describeError } from "./format.js";
import { DAEMON_UNIT } from "./presence.js";
import { SystemdUnit } from "./systemdUnit.js";
import type {
  EffectInfo,
  EffectSettings,
  SourceDeviceInfo,
  StatusSnapshot,
} from "./types.js";
import { Dp2VarlinkClient } from "./varlink.js";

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
    private link!: DaemonLink;
    private status!: StatusSnapshot | null;
    private sourceList!: SourceDeviceInfo[];
    private effectList!: EffectInfo[];
    private sources!: SourceMenuController;
    private models!: ModelMenuController;
    private camera!: CameraView;
    private lastMenuKey!: string;
    private effects!: EffectMenuController;

    effectMenu!: PopupMenu.PopupSubMenuMenuItem;
    modelMenu!: PopupMenu.PopupSubMenuMenuItem;
    sourceMenu!: PopupMenu.PopupSubMenuMenuItem;

    private optionsSection!: PopupMenu.PopupMenuSection;

    override _init(): void {
      super._init(0.5, "Depth Pro 2 Camera", false);

      this.extensionPath = "";
      this.client = new Dp2VarlinkClient();
      this.cancellable = new Gio.Cancellable();
      this.previewPoller = new Poller(PREVIEW_INTERVAL_MS, () =>
        this.pollPreviewOnce(),
      );
      this.status = null;
      this.sourceList = [];
      this.effectList = [];
      this.lastMenuKey = "";

      this.add_child(buildPanelIconBox());
      this.buildMenu();
      this.link = new DaemonLink(
        this.client,
        new SystemdUnit(DAEMON_UNIT),
        [(cancellable) => this.models.watch(cancellable)],
        {
          status: (status) => this.applyStatus(status),
          sources: (sources) => this.applySources(sources),
          effects: (effects) => {
            this.effectList = effects;
            this.renderMenus();
          },
          started: () => this.togglePreview(),
          stopped: () => {
            this.togglePreview();
            this.status = null;
            this.camera.showNotRunning();
          },
          failed: (action, err) => this.logFailure(action)(err),
        },
        this.cancellable,
      );
      this.link.start();
      this.menu.connect("open-state-changed", () => this.togglePreview());
    }

    /** Polls the preview while the menu is open and the daemon runs. */
    private togglePreview(): void {
      if (this.menu.isOpen && this.link.daemonPresence === "running") {
        this.previewPoller.start();
      } else {
        this.previewPoller.stop();
      }
    }

    setExtensionPath(path: string): void {
      this.extensionPath = path;
    }

    /**
     * Returns a rejection handler that logs and notifies a failure to do
     * `action`, for a request that the user made.
     */
    private reportFailure(action: string): (err: unknown) => void {
      return (err: unknown) => {
        if (this.cancellable.is_cancelled()) {
          return;
        }
        logError(err, `dp2 could not ${action}`);
        notifyUser(`Could not ${action}: ${describeError(err)}`);
      };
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
        (on) =>
          void this.setCameraOn(on).catch(
            this.reportFailure("switch the camera"),
          ),
        () =>
          void this.client
            .resetDepthState(this.cancellable)
            .catch(this.reportFailure("reset the depth state")),
      );
      ({
        effectMenu: this.effectMenu,
        optionsSection: this.optionsSection,
        modelMenu: this.modelMenu,
        sourceMenu: this.sourceMenu,
      } = items);
      this.camera = new CameraView(items.previewItem, items.cameraSwitch);
      this.sources = new SourceMenuController(this.sourceMenu, {
        select: (name) => this.selectSource(name),
        importVideo: (path) => this.importVideoPath(path),
        onFailure: (action) => this.reportFailure(action),
      });
      this.effects = new EffectMenuController(
        this.effectMenu,
        this.optionsSection,
        {
          select: (id) =>
            void this.selectEffect(id).catch(
              this.reportFailure("change the effect"),
            ),
          apply: (next) =>
            void this.applyEffect(next).catch(
              this.reportFailure("change the effect's option"),
            ),
        },
      );
      this.models = createModelMenuController(
        this.modelMenu,
        () => this.extensionPath,
        {
          client: this.client.models,
          cancellable: this.cancellable,
          jobsChanged: (jobs) => this.effects.jobsChanged(jobs),
        },
      );
    }

    private setCameraOn(on: boolean): Promise<void> {
      return this.runAction(() =>
        on
          ? this.client.start(this.cancellable)
          : this.client.stop(this.cancellable),
      );
    }

    /** The sequence number of the preview frame shown, or -1. */
    get lastPreviewSeq(): number {
      return this.camera.shownSequence;
    }

    /**
     * Shows the menus for the latest status, sources, effects and jobs. The
     * streams deliver each part, and nothing is shown until a status has
     * arrived.
     */
    private renderMenus(): void {
      if (!this.status) {
        return;
      }
      this.lastMenuKey = menuKey(this.status);
      this.camera.showStatus(this.status, this.sourceList);
      this.effects.show(this.status, this.effectList, [
        ...this.models.unfinishedJobs,
      ]);
      this.sources.show(this.status, this.sourceList);
    }

    /**
     * Runs `op`. The streams deliver the changes that it makes. If it fails,
     * the menus show the last state again, so a control that the user moved,
     * such as the camera switch, returns to the daemon's actual position.
     */
    private async runAction(op: () => Promise<unknown>): Promise<void> {
      try {
        await op();
      } catch (err) {
        this.renderMenus();
        throw err;
      }
    }

    private applyEffect(effectSettings: EffectSettings): Promise<void> {
      return this.runAction(() =>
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
      return this.runAction(() =>
        this.client.setSource(name, this.cancellable),
      );
    }

    importVideoPath(path: string): Promise<void> {
      return this.runAction(() =>
        this.client.importVideo(path, true, this.cancellable),
      );
    }

    async pollPreviewOnce(): Promise<void> {
      this.camera.showFrame(
        await this.client.getPreview(288, this.cancellable),
      );
    }

    /**
     * Shows a status from the status stream. The menus are drawn again only
     * when something that they list changes, because the metrics change up
     * to once a second.
     */
    private applyStatus(status: StatusSnapshot): void {
      this.status = status;
      this.models.setActiveModel(status.active_model ?? null);
      if (menuKey(status) === this.lastMenuKey) {
        this.camera.showStatus(status, this.sourceList);
        return;
      }
      this.renderMenus();
    }

    /** Shows a list of sources from the source stream. */
    private applySources(sources: SourceDeviceInfo[]): void {
      this.sourceList = sources;
      this.renderMenus();
    }

    override destroy(): void {
      this.link.stop();
      this.previewPoller.stop();
      this.cancellable.cancel();
      super.destroy();
    }
  },
);
