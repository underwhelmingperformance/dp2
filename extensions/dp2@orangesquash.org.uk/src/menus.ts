// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Gio from "gi://Gio";
import St from "gi://St";
import * as Main from "resource:///org/gnome/shell/ui/main.js";
import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { cleanSourceLabel } from "./format.js";
import { PreviewMenuItem } from "./preview.js";
import type { EffectInfo, EffectSettings, SourceDeviceInfo } from "./types.js";

const NOTIFICATION_TITLE = "Depth Pro 2 Camera";

/** Shows `body` in a GNOME Shell notification from the extension. */
export function notifyUser(body: string): void {
  Main.notify(NOTIFICATION_TITLE, body);
}

export const EFFECT_ICONS: Readonly<Record<string, string>> = {
  "background-blur": "view-reveal-symbolic",
  "depth-of-field": "camera-photo-symbolic",
  "background-replace": "image-x-generic-symbolic",
  "colour-pop": "applications-graphics-symbolic",
  "depth-fog": "weather-fog-symbolic",
  "depth-contours": "find-location-symbolic",
  "depth-relight": "display-brightness-symbolic",
  "anaglyph-3d": "video-display-symbolic",
  "depth-map": "preferences-color-symbolic",
  "split-view": "view-dual-symbolic",
  passthrough: "camera-web-symbolic",
};

const EFFECT_GROUPS: readonly (readonly string[])[] = [
  ["background-blur", "depth-of-field", "background-replace", "colour-pop"],
  ["depth-fog", "depth-contours", "depth-relight", "anaglyph-3d"],
  ["depth-map", "split-view", "passthrough"],
];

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

/** What the Effect submenu shows besides the list of effects. */
export interface EffectMenuState {
  active: EffectSettings;
  /** A note for the submenu's label while the active effect cannot run. */
  waitNote: string | null;
  /** Whether a depth model is loaded, which depth effects need. */
  modelLoaded: boolean;
}

function addEffectItem(
  menu: PopupMenu.PopupMenuBase,
  effect: EffectInfo,
  state: EffectMenuState,
  onSelect: (id: string) => void,
): void {
  const iconName = EFFECT_ICONS[effect.id] ?? "applications-graphics-symbolic";
  const item = new PopupMenu.PopupImageMenuItem(effect.name, iconName);
  item.setOrnament(
    state.active.id === effect.id
      ? PopupMenu.Ornament.CHECK
      : PopupMenu.Ornament.NONE,
  );
  item.setSensitive(!effect.requires_depth || state.modelLoaded);
  item.connect("activate", () => onSelect(effect.id));
  menu.addMenuItem(item);
}

/**
 * Sets the Effect submenu's label and icon, and explains why the depth
 * effects are disabled while no model is loaded.
 */
function drawEffectMenuHeader(
  effectMenu: PopupMenu.PopupSubMenuMenuItem,
  byId: ReadonlyMap<string, EffectInfo>,
  state: EffectMenuState,
): void {
  const activeInfo = byId.get(state.active.id);
  const note = state.waitNote ? ` (${state.waitNote})` : "";
  effectMenu.label.text = activeInfo
    ? `Effect: ${activeInfo.name}${note}`
    : "Effect";
  effectMenu.icon.icon_name =
    EFFECT_ICONS[state.active.id] ?? "preferences-color-symbolic";

  const depthEffects = [...byId.values()].some(
    (effect) => effect.requires_depth,
  );
  if (!state.modelLoaded && depthEffects) {
    const notice = new PopupMenu.PopupMenuItem(
      "Effects that use depth need a model",
    );
    notice.setSensitive(false);
    effectMenu.menu.addMenuItem(notice);
  }
}

export function populateEffectMenu(
  effectMenu: PopupMenu.PopupSubMenuMenuItem,
  effects: readonly EffectInfo[],
  state: EffectMenuState,
  onSelect: (id: string) => void,
): void {
  effectMenu.menu.removeAll();
  const byId = new Map(effects.map((effect) => [effect.id, effect]));
  drawEffectMenuHeader(effectMenu, byId, state);

  const seen = new Set<string>();
  let addedAny = false;
  for (const group of EFFECT_GROUPS) {
    const items = group
      .map((id) => byId.get(id))
      .filter((item): item is EffectInfo => item !== undefined);
    if (items.length === 0) {
      continue;
    }
    if (addedAny) {
      effectMenu.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
    }
    for (const effect of items) {
      seen.add(effect.id);
      addEffectItem(effectMenu.menu, effect, state, onSelect);
    }
    addedAny = true;
  }

  const extras = effects.filter((effect) => !seen.has(effect.id));
  if (extras.length > 0 && addedAny) {
    effectMenu.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
  }
  for (const effect of extras) {
    addEffectItem(effectMenu.menu, effect, state, onSelect);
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

export function buildPanelIconBox(): St.BoxLayout {
  const panelBox = new St.BoxLayout({
    style_class: "panel-status-menu-box dp2-panel-box",
  });
  panelBox.add_child(
    new St.Icon({
      icon_name: "camera-video-symbolic",
      style_class: "system-status-icon",
    }),
  );
  return panelBox;
}

export function createSubMenu(
  title: string,
  iconName: string,
): PopupMenu.PopupSubMenuMenuItem {
  const item = new PopupMenu.PopupSubMenuMenuItem(title, true);
  item.icon.icon_name = iconName;
  return item;
}

/** The items of the indicator's menu that the indicator updates. */
export interface IndicatorMenuItems {
  previewItem: InstanceType<typeof PreviewMenuItem>;
  effectMenu: PopupMenu.PopupSubMenuMenuItem;
  optionsSection: PopupMenu.PopupMenuSection;
  modelMenu: PopupMenu.PopupSubMenuMenuItem;
  sourceMenu: PopupMenu.PopupSubMenuMenuItem;
  /** The camera switch, which is off while the camera state is `stopped`. */
  cameraSwitch: PopupMenu.PopupSwitchMenuItem;
}

/**
 * Lays out the indicator's menu: the preview, the effect, model and source
 * submenus, the camera switch and the depth reset action.
 */
export function buildIndicatorMenu(
  menu: PopupMenu.PopupMenuBase,
  onCameraToggled: (on: boolean) => void,
  onResetDepth: () => void,
): IndicatorMenuItems {
  menu.box.add_style_class_name("dp2-menu");
  const previewItem = new PreviewMenuItem();
  menu.addMenuItem(previewItem);
  menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

  const effectMenu = createSubMenu("Effect", "preferences-color-symbolic");
  menu.addMenuItem(effectMenu);
  const optionsSection = new PopupMenu.PopupMenuSection();
  menu.addMenuItem(optionsSection);
  menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

  const modelMenu = createSubMenu("Model", "applications-science-symbolic");
  menu.addMenuItem(modelMenu);
  const sourceMenu = createSubMenu("Input Source", "camera-web-symbolic");
  menu.addMenuItem(sourceMenu);
  menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

  const cameraSwitch = new PopupMenu.PopupSwitchMenuItem(
    "Virtual Camera",
    true,
  );
  cameraSwitch.connect("toggled", (_item, on) => onCameraToggled(on));
  menu.addMenuItem(cameraSwitch);
  const resetItem = new PopupMenu.PopupImageMenuItem(
    "Reset Depth State",
    "view-refresh-symbolic",
  );
  resetItem.connect("activate", onResetDepth);
  menu.addMenuItem(resetItem);

  return {
    previewItem,
    effectMenu,
    optionsSection,
    modelMenu,
    sourceMenu,
    cameraSwitch,
  };
}
