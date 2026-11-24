// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import Clutter from "gi://Clutter";
import Gio from "gi://Gio";
import GLib from "gi://GLib";
import St from "gi://St";

import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import {
  modelIconName,
  shortModelLabel,
  type EffectSettings,
  type LinkedOption,
  type ModelInfo,
} from "./types.js";

const COLORMAPS: readonly LinkedOption[] = [
  { id: "turbo", label: "Turbo" },
  { id: "viridis", label: "Viridis" },
  { id: "magma", label: "Magma" },
  { id: "grayscale", label: "Grey" },
];

const DOF_BLUR_OPTIONS: readonly LinkedOption[] = [
  { id: "4", label: "Soft" },
  { id: "8", label: "Medium" },
  { id: "14", label: "Strong" },
];

const DOF_FOCUS_OPTIONS: readonly LinkedOption[] = [
  { id: "auto", label: "Auto" },
  { id: "1.0", label: "Near" },
  { id: "2.5", label: "Mid" },
  { id: "5.0", label: "Far" },
];

const BG_BLUR_CUTOFFS: readonly LinkedOption[] = [
  { id: "1.5", label: "1.5m" },
  { id: "2.5", label: "2.5m" },
  { id: "4.0", label: "4.0m" },
];

const BG_BACKDROPS: readonly LinkedOption[] = [
  { id: "gradient", label: "Sunset" },
  { id: "#1b3a57", label: "Studio" },
  { id: "#1f2428", label: "Dark" },
  { id: "#00b140", label: "Chroma" },
];

function linkedButtonClasses(
  index: number,
  total: number,
  isActive: boolean,
): string {
  const classes = ["dp2-linked-button"];
  if (index === 0) {
    classes.push("dp2-linked-first");
  }
  if (index === total - 1) {
    classes.push("dp2-linked-last");
  }
  if (isActive) {
    classes.push("dp2-linked-active");
  }
  return classes.join(" ");
}

export function buildActionButton(
  iconName: string,
  labelText: string,
): St.Button {
  const content = new St.BoxLayout({
    x_align: Clutter.ActorAlign.CENTER,
    y_align: Clutter.ActorAlign.CENTER,
    style_class: "dp2-button-content",
  });
  content.add_child(new St.Icon({ icon_name: iconName, icon_size: 14 }));
  content.add_child(
    new St.Label({ text: labelText, y_align: Clutter.ActorAlign.CENTER }),
  );
  return new St.Button({
    child: content,
    can_focus: true,
    x_expand: true,
    style_class: "dp2-footer-button",
  });
}

function buildModelButton(
  extensionPath: string,
  model: ModelInfo,
  styleClass: string,
  onSelect: (id: string) => void,
): St.Button {
  const iconPath = GLib.build_filenamev([
    extensionPath,
    "icons",
    `${modelIconName(model)}.svg`,
  ]);
  const content = new St.BoxLayout({
    x_align: Clutter.ActorAlign.CENTER,
    y_align: Clutter.ActorAlign.CENTER,
    style_class: "dp2-button-content",
  });
  content.add_child(
    new St.Icon({ gicon: Gio.icon_new_for_string(iconPath), icon_size: 14 }),
  );
  content.add_child(
    new St.Label({
      text: shortModelLabel(model),
      y_align: Clutter.ActorAlign.CENTER,
    }),
  );

  const btn = new St.Button({
    child: content,
    can_focus: model.available,
    reactive: model.available,
    x_expand: true,
    style_class: styleClass,
  });
  if (model.available) {
    btn.connect("clicked", () => onSelect(model.id));
  }
  return btn;
}

export function buildModelRow(
  extensionPath: string,
  models: readonly ModelInfo[],
  activeModelId: string | null,
  onSelect: (id: string) => void,
): PopupMenu.PopupBaseMenuItem {
  const rowItem = new PopupMenu.PopupBaseMenuItem({
    reactive: false,
    can_focus: false,
    style_class: "dp2-segmented-item",
  });
  const linked = new St.BoxLayout({
    x_expand: true,
    style_class: "dp2-linked",
  });

  for (const [index, model] of models.entries()) {
    const classes = linkedButtonClasses(
      index,
      models.length,
      model.id === activeModelId,
    );
    linked.add_child(buildModelButton(extensionPath, model, classes, onSelect));
  }

  rowItem.add_child(linked);
  return rowItem;
}

export function buildLinkedRow(
  options: readonly LinkedOption[],
  activeId: string,
  onSelect: (id: string) => void,
): PopupMenu.PopupBaseMenuItem {
  const rowItem = new PopupMenu.PopupBaseMenuItem({
    reactive: false,
    can_focus: false,
    style_class: "dp2-segmented-item",
  });
  const linked = new St.BoxLayout({
    x_expand: true,
    style_class: "dp2-linked",
  });

  for (const [index, opt] of options.entries()) {
    const btn = new St.Button({
      label: opt.label,
      can_focus: true,
      x_expand: true,
      style_class: linkedButtonClasses(
        index,
        options.length,
        opt.id === activeId,
      ),
    });
    btn.connect("clicked", () => onSelect(opt.id));
    linked.add_child(btn);
  }

  rowItem.add_child(linked);
  return rowItem;
}

function populateDepthMapOptions(
  section: PopupMenu.PopupMenuSection,
  activeEffect: EffectSettings,
  onApply: (next: EffectSettings) => void,
): void {
  section.addMenuItem(
    buildLinkedRow(COLORMAPS, activeEffect.colormap ?? "turbo", (colormap) => {
      onApply({ ...activeEffect, colormap });
    }),
  );
  const invertToggle = new PopupMenu.PopupSwitchMenuItem(
    "Invert Depth",
    Boolean(activeEffect.invert),
  );
  invertToggle.connect("toggled", (_item, state) => {
    onApply({ ...activeEffect, invert: state });
  });
  section.addMenuItem(invertToggle);
}

export function buildFooterItem(
  onReset: () => void,
  onStop: () => void,
): PopupMenu.PopupBaseMenuItem {
  const footerItem = new PopupMenu.PopupBaseMenuItem({
    reactive: false,
    can_focus: false,
    style_class: "dp2-footer-item",
  });
  const row = new St.BoxLayout({
    x_expand: true,
    style_class: "dp2-footer-row",
  });

  const resetBtn = buildActionButton("view-refresh-symbolic", "Reset Depth");
  resetBtn.connect("clicked", onReset);

  const stopBtn = buildActionButton("media-playback-stop-symbolic", "Stop");
  stopBtn.add_style_class_name("dp2-footer-stop");
  stopBtn.connect("clicked", onStop);

  row.add_child(resetBtn);
  row.add_child(stopBtn);
  footerItem.add_child(row);
  return footerItem;
}

export function populateEffectOptions(
  section: PopupMenu.PopupMenuSection,
  activeEffect: EffectSettings,
  onApply: (next: EffectSettings) => void,
): void {
  section.removeAll();
  const params = activeEffect.parameters ?? {};
  const patch = (next: Record<string, string>): void =>
    onApply({
      id: activeEffect.id,
      parameters: { ...activeEffect.parameters, ...next },
    });

  if (activeEffect.id === "depth-map") {
    populateDepthMapOptions(section, activeEffect, onApply);
    return;
  }
  if (activeEffect.id === "depth-of-field") {
    section.addMenuItem(
      buildLinkedRow(DOF_BLUR_OPTIONS, params["blur_radius"] ?? "8", (r) =>
        patch({ blur_radius: r }),
      ),
    );
    section.addMenuItem(
      buildLinkedRow(DOF_FOCUS_OPTIONS, params["focus_meters"] ?? "auto", (f) =>
        patch({ focus_meters: f }),
      ),
    );
    return;
  }
  if (activeEffect.id === "background-blur") {
    section.addMenuItem(
      buildLinkedRow(
        BG_BLUR_CUTOFFS,
        params["threshold_meters"] ?? "2.5",
        (t) => patch({ threshold_meters: t }),
      ),
    );
    return;
  }
  if (activeEffect.id === "background-replace") {
    section.addMenuItem(
      buildLinkedRow(BG_BACKDROPS, params["background"] ?? "gradient", (bg) =>
        patch({ background: bg }),
      ),
    );
  }
}
