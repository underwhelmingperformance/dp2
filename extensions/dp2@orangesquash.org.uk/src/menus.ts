// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import GLib from "gi://GLib";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import {
  cleanSourceLabel,
  modelDisplayLabel,
  modelIconName,
  type EffectInfo,
  type EffectSettings,
  type ModelInfo,
  type SourceDeviceInfo,
} from "./types.js";

export const EFFECT_ICONS: Readonly<Record<string, string>> = {
  "depth-map": "preferences-color-symbolic",
  "depth-of-field": "camera-photo-symbolic",
  "background-blur": "view-reveal-symbolic",
  "background-replace": "image-x-generic-symbolic",
  "split-view": "view-dual-symbolic",
  passthrough: "camera-web-symbolic",
};

export function chooseVideoWithZenity(): Promise<string> {
  const proc = Gio.Subprocess.new(
    [
      "zenity",
      "--file-selection",
      "--title=Choose Looping Video for Depth Pro 2",
      "--file-filter=Video files | *.mp4 *.webm *.mkv *.mov *.avi *.m4v",
    ],
    Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_PIPE,
  );

  return new Promise<string>((resolve, reject) => {
    proc.communicate_utf8_async(null, null, (sub, res) => {
      try {
        const [, out] = sub.communicate_utf8_finish(res);
        resolve(sub.get_successful() ? (out ?? "").trim() : "");
      } catch (err) {
        reject(err);
      }
    });
  });
}

function modelGIcon(extensionPath: string, model: ModelInfo): Gio.Icon {
  const iconPath = GLib.build_filenamev([
    extensionPath,
    "icons",
    `${modelIconName(model)}.svg`,
  ]);
  return Gio.icon_new_for_string(iconPath);
}

export function populateEffectMenu(
  effectMenu: PopupMenu.PopupSubMenuMenuItem,
  effects: readonly EffectInfo[],
  activeEffect: EffectSettings,
  onSelect: (id: string) => void,
): void {
  effectMenu.menu.removeAll();

  const activeInfo = effects.find((effect) => effect.id === activeEffect.id);
  effectMenu.label.text = activeInfo ? `Effect: ${activeInfo.name}` : "Effect";
  effectMenu.icon.icon_name =
    EFFECT_ICONS[activeEffect.id] ?? "preferences-color-symbolic";

  for (const effect of effects) {
    const iconName =
      EFFECT_ICONS[effect.id] ?? "applications-graphics-symbolic";
    const item = new PopupMenu.PopupImageMenuItem(effect.name, iconName);
    item.setOrnament(
      activeEffect.id === effect.id
        ? PopupMenu.Ornament.CHECK
        : PopupMenu.Ornament.NONE,
    );
    item.connect("activate", () => onSelect(effect.id));
    effectMenu.menu.addMenuItem(item);
  }
}

export function populateModelMenu(
  modelMenu: PopupMenu.PopupSubMenuMenuItem,
  extensionPath: string,
  models: readonly ModelInfo[],
  activeModelId: string | null,
  onSelect: (id: string) => void,
): void {
  modelMenu.menu.removeAll();
  modelMenu.visible = models.length > 0;
  if (models.length === 0) {
    return;
  }

  const activeModel = models.find((model) => model.id === activeModelId);
  if (activeModel) {
    modelMenu.label.text = `Model: ${modelDisplayLabel(activeModel)}`;
    modelMenu.icon.gicon = modelGIcon(extensionPath, activeModel);
  } else {
    modelMenu.label.text = "Model";
    modelMenu.icon.icon_name = "applications-science-symbolic";
  }

  for (const model of models) {
    const item = new PopupMenu.PopupImageMenuItem(
      modelDisplayLabel(model),
      modelGIcon(extensionPath, model),
    );
    item.setSensitive(model.available);
    item.setOrnament(
      model.id === activeModelId
        ? PopupMenu.Ornament.CHECK
        : PopupMenu.Ornament.NONE,
    );
    if (model.available) {
      item.connect("activate", () => onSelect(model.id));
    }
    modelMenu.menu.addMenuItem(item);
  }
}

function updateSourceMenuHeader(
  sourceMenu: PopupMenu.PopupSubMenuMenuItem,
  sources: readonly SourceDeviceInfo[],
  activeSourceName: string,
): void {
  const activeSource = sources.find((src) => src.name === activeSourceName);
  if (!activeSource) {
    sourceMenu.label.text = "Input Source";
    sourceMenu.icon.icon_name = "camera-web-symbolic";
    return;
  }
  const label = cleanSourceLabel(activeSource.description, activeSource.name);
  sourceMenu.label.text = `Source: ${label}`;
  sourceMenu.icon.icon_name = activeSource.is_imported_video
    ? "video-x-generic-symbolic"
    : "camera-web-symbolic";
}

export function populateSourceMenu(
  sourceMenu: PopupMenu.PopupSubMenuMenuItem,
  sources: readonly SourceDeviceInfo[],
  activeSourceName: string,
  onSelectSource: (name: string) => void,
  onChooseVideo: () => void,
): void {
  sourceMenu.menu.removeAll();
  updateSourceMenuHeader(sourceMenu, sources, activeSourceName);

  for (const src of sources) {
    const iconName = src.is_imported_video
      ? "video-x-generic-symbolic"
      : "camera-web-symbolic";
    const label = cleanSourceLabel(src.description, src.name);
    const item = new PopupMenu.PopupImageMenuItem(label, iconName);
    item.setOrnament(
      src.name === activeSourceName
        ? PopupMenu.Ornament.CHECK
        : PopupMenu.Ornament.NONE,
    );
    item.connect("activate", () => onSelectSource(src.name));
    sourceMenu.menu.addMenuItem(item);
  }

  if (sources.length > 0) {
    sourceMenu.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
  }

  const chooseVideo = new PopupMenu.PopupImageMenuItem(
    "Choose Video…",
    "document-open-symbolic",
  );
  chooseVideo.connect("activate", onChooseVideo);
  sourceMenu.menu.addMenuItem(chooseVideo);
}

export function createSubMenu(
  title: string,
  iconName: string,
): PopupMenu.PopupSubMenuMenuItem {
  const item = new PopupMenu.PopupSubMenuMenuItem(title, true);
  item.icon.icon_name = iconName;
  return item;
}

export function addActionMenuItems(
  menu: PopupMenu.PopupMenuBase,
  onResetDepth: () => void,
  onStopService: () => void,
): void {
  const resetItem = new PopupMenu.PopupImageMenuItem(
    "Reset Depth State",
    "view-refresh-symbolic",
  );
  resetItem.connect("activate", onResetDepth);
  menu.addMenuItem(resetItem);

  const stopItem = new PopupMenu.PopupImageMenuItem(
    "Stop Virtual Camera",
    "media-playback-stop-symbolic",
  );
  stopItem.connect("activate", onStopService);
  menu.addMenuItem(stopItem);
}
