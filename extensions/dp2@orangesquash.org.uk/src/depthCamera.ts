// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";

import { gettext as _ } from "resource:///org/gnome/shell/extensions/extension.js";
import * as Main from "resource:///org/gnome/shell/ui/main.js";

import { REPLY_TIMEOUT_MS, VarlinkChannel } from "./channel.js";
import { Dp2Client } from "./client.js";
import { DaemonLink } from "./daemonLink.js";
import type { DownloadFailure } from "./jobLedger.js";
import { JobLedger } from "./jobLedger.js";
import { logFailure } from "./log.js";
import { loadPreview } from "./nativePreview.js";
import { Notifier } from "./notifications.js";
import { type PerformanceAction, performanceWarning } from "./performance.js";
import { DAEMON_UNIT } from "./presence.js";
import { DepthCameraIndicator } from "./indicator.js";
import { DepthCameraToggle } from "./quickSettings.js";
import { openSettings, type SettingsPage } from "./settingsApp.js";
import { connectUnixSocket, resolveSocketPath } from "./socket.js";
import {
  applyEvent,
  type DaemonEvent,
  type DaemonState,
  INITIAL_STATE,
} from "./state.js";
import { SystemdUnit } from "./systemdUnit.js";
import { failureTitle, placeholderText, type UserAction } from "./text.js";
import {
  indicatorView,
  loadingModel,
  menuBody,
  previewPlaceholder,
  toggleView,
} from "./views.js";

type QuickSettings = NonNullable<typeof Main.panel.statusArea.quickSettings>;

/**
 * The extension's Quick Settings toggle and top-bar indicator, driven by the
 * daemon's streams. Requests that fail are reported in a notification. A
 * model download that fails is notified only while the Quick Settings menu
 * is closed, because the menu shows the failure itself.
 */
export class DepthCamera {
  private readonly cancellable = new Gio.Cancellable();
  private readonly client: Dp2Client;
  private readonly ledger = new JobLedger();
  private readonly notifier = new Notifier();
  private readonly indicator: InstanceType<typeof DepthCameraIndicator>;
  private readonly toggle: InstanceType<typeof DepthCameraToggle>;
  private readonly link: DaemonLink;
  private readonly menuHandler: number;
  private readonly quickSettings: QuickSettings;
  private state: DaemonState = INITIAL_STATE;

  constructor(directory: string) {
    const quickSettings = Main.panel.statusArea.quickSettings;
    if (quickSettings === undefined) {
      throw new Error("dp2: the top bar has no Quick Settings menu");
    }
    this.quickSettings = quickSettings;

    this.client = new Dp2Client(
      new VarlinkChannel(
        resolveSocketPath(),
        connectUnixSocket,
        REPLY_TIMEOUT_MS,
      ),
    );
    this.indicator = new DepthCameraIndicator();
    this.toggle = new DepthCameraToggle();
    this.toggle.setHandlers({
      setCamera: (on) =>
        this.request(on ? "start_camera" : "stop_camera", () =>
          this.client.call(on ? "Start" : "Stop", {}, this.cancellable, null),
        ),
      selectEffect: (id) =>
        this.request("change_effect", () =>
          this.client.call(
            "SetEffect",
            { effect: { id, depth_map: null, parameters: null } },
            this.cancellable,
            null,
          ),
        ),
      download: (model) =>
        this.request("download_model", () =>
          this.client.call("DownloadModel", { id: model }, this.cancellable),
        ),
      chooseModel: () => this.open("models"),
      warningAction: (action) => this.runWarningAction(action),
    });
    this.indicator.quickSettingsItems.push(this.toggle);
    this.quickSettings.addExternalIndicator(this.indicator);

    this.link = this.connectDaemon(directory);
    this.menuHandler = this.toggle.menu.connect(
      "open-state-changed",
      (_menu, open) => this.menuOpened(open),
    );
    this.link.start();
  }

  destroy(): void {
    this.toggle.menu.disconnect(this.menuHandler);
    this.link.stop();
    this.cancellable.cancel();
    this.notifier.destroy();
    this.toggle.destroy();
    this.indicator.destroy();
  }

  private connectDaemon(directory: string): DaemonLink {
    return new DaemonLink(
      this.client,
      new SystemdUnit(DAEMON_UNIT),
      (event) => this.apply(event),
      (err) => logFailure(err, "dp2: following the daemon failed"),
      {
        load: () => loadPreview(directory),
        present: (texture) => {
          this.toggle.showTexture(texture);
          if (texture === null) {
            this.renderPreview();
          }
        },
      },
    );
  }

  private menuOpened(open: boolean): void {
    this.link.followPreview(open);
    if (open) {
      this.ledger.acknowledge();
      this.render();
    }
  }

  private apply(event: DaemonEvent): void {
    this.state = applyEvent(this.state, event);
    if (event.kind === "models") {
      for (const failure of this.ledger.update(event.models)) {
        this.downloadFailed(failure);
      }
    }
    if (event.kind === "stopped") {
      this.ledger.clear();
    }
    this.render();
  }

  private render(): void {
    this.toggle.render(
      toggleView(this.state),
      menuBody(this.state, this.ledger),
      performanceWarning(this.state),
    );
    this.renderPreview();
    this.indicator.render(indicatorView(this.state, this.ledger));
  }

  private renderPreview(): void {
    this.toggle.showFrame(
      this.state.preview,
      placeholderText(previewPlaceholder(this.state)),
    );
    this.toggle.showLoading(loadingModel(this.state));
  }

  private downloadFailed(failure: DownloadFailure): void {
    if (this.quickSettings.menu.isOpen) {
      return;
    }
    const name =
      this.state.models?.models.find((model) => model.id === failure.model)
        ?.name ?? failure.model;
    const anyDownloaded =
      this.state.models?.models.some((model) => model.state === "local") ??
      false;
    this.notifier.notify(
      _("Model Download Failed"),
      _(
        "{model} could not be downloaded. Trying again continues where it stopped.",
      ).replace("{model}", _(name)),
      () => {
        if (anyDownloaded) {
          this.open("models");
          return;
        }
        this.quickSettings.menu.open();
        this.toggle.menu.open();
      },
    );
  }

  private runWarningAction(action: PerformanceAction): void {
    switch (action.kind) {
      case "use_small":
        this.request("change_model", () =>
          this.client.call("SetModel", { id: action.model }, this.cancellable),
        );
        return;
      case "get_small":
      case "turn_off_steady_depth":
        this.open("models");
    }
  }

  private open(page: SettingsPage): void {
    try {
      openSettings(page);
    } catch (err) {
      this.failed("open_settings", err);
    }
  }

  private request(action: UserAction, run: () => Promise<unknown>): void {
    run().catch((err: unknown) => {
      if (!this.cancellable.is_cancelled()) {
        this.failed(action, err);
      }
    });
  }

  private failed(action: UserAction, err: unknown): void {
    logFailure(err, `dp2: ${action}`);
    this.notifier.notify(
      failureTitle(action),
      err instanceof Error ? err.message : String(err),
      null,
    );
    this.render();
  }
}
