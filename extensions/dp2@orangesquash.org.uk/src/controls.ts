// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import type { ChoiceOption, EffectSettings } from "./types.js";

const COLORMAPS: readonly ChoiceOption[] = [
  { id: "turbo", label: "Turbo" },
  { id: "viridis", label: "Viridis" },
  { id: "magma", label: "Magma" },
  { id: "grayscale", label: "Greyscale" },
];

const DOF_BLUR_OPTIONS: readonly ChoiceOption[] = [
  { id: "4", label: "Soft" },
  { id: "8", label: "Medium" },
  { id: "14", label: "Strong" },
];

const DOF_FOCUS_OPTIONS: readonly ChoiceOption[] = [
  { id: "auto", label: "Auto" },
  { id: "1.0", label: "Near" },
  { id: "2.5", label: "Mid" },
  { id: "5.0", label: "Far" },
];

const BG_BLUR_CUTOFFS: readonly ChoiceOption[] = [
  { id: "1.5", label: "1.5 m" },
  { id: "2.5", label: "2.5 m" },
  { id: "4.0", label: "4.0 m" },
];

const BG_BACKDROPS: readonly ChoiceOption[] = [
  { id: "gradient", label: "Sunset" },
  { id: "#1b3a57", label: "Studio" },
  { id: "#1f2428", label: "Dark" },
  { id: "#00b140", label: "Chroma" },
];

function buildChoiceSubMenu(
  title: string,
  iconName: string,
  options: readonly ChoiceOption[],
  activeId: string,
  onSelect: (id: string) => void,
): PopupMenu.PopupSubMenuMenuItem {
  const activeOption = options.find((opt) => opt.id === activeId);
  const label = activeOption ? `${title}: ${activeOption.label}` : title;
  const subMenu = new PopupMenu.PopupSubMenuMenuItem(label, true);
  subMenu.icon.icon_name = iconName;

  for (const opt of options) {
    const item = new PopupMenu.PopupMenuItem(opt.label);
    item.setOrnament(
      opt.id === activeId ? PopupMenu.Ornament.CHECK : PopupMenu.Ornament.NONE,
    );
    item.connect("activate", () => onSelect(opt.id));
    subMenu.menu.addMenuItem(item);
  }

  return subMenu;
}

function withParam(
  active: EffectSettings,
  key: string,
  value: string,
): EffectSettings {
  return {
    ...active,
    parameters: { ...active.parameters, [key]: value },
  };
}

function addDepthMapOptions(
  section: PopupMenu.PopupMenuSection,
  active: EffectSettings,
  onApply: (next: EffectSettings) => void,
  registerSubMenu: (menu: PopupMenu.PopupSubMenuMenuItem) => void,
): void {
  const colormap = active.colormap ?? "turbo";
  const colormapMenu = buildChoiceSubMenu(
    "Colour Map",
    "color-select-symbolic",
    COLORMAPS,
    colormap,
    (id) => onApply({ ...active, id: "depth-map", colormap: id }),
  );
  registerSubMenu(colormapMenu);
  section.addMenuItem(colormapMenu);

  const invertItem = new PopupMenu.PopupSwitchMenuItem(
    "Invert Depth",
    Boolean(active.invert),
  );
  invertItem.connect("toggled", (_item, state) => {
    onApply({ ...active, id: "depth-map", invert: state });
  });
  section.addMenuItem(invertItem);
}

function addDofOptions(
  section: PopupMenu.PopupMenuSection,
  active: EffectSettings,
  params: Record<string, string>,
  onApply: (next: EffectSettings) => void,
  registerSubMenu: (menu: PopupMenu.PopupSubMenuMenuItem) => void,
): void {
  const blurMenu = buildChoiceSubMenu(
    "Blur Strength",
    "camera-photo-symbolic",
    DOF_BLUR_OPTIONS,
    params.blur_radius ?? "8",
    (id) => onApply(withParam(active, "blur_radius", id)),
  );
  registerSubMenu(blurMenu);
  section.addMenuItem(blurMenu);

  const focusMenu = buildChoiceSubMenu(
    "Focus Distance",
    "find-location-symbolic",
    DOF_FOCUS_OPTIONS,
    params.focus_meters ?? "auto",
    (id) => onApply(withParam(active, "focus_meters", id)),
  );
  registerSubMenu(focusMenu);
  section.addMenuItem(focusMenu);
}

function addBackgroundOptions(
  section: PopupMenu.PopupMenuSection,
  active: EffectSettings,
  params: Record<string, string>,
  onApply: (next: EffectSettings) => void,
  registerSubMenu: (menu: PopupMenu.PopupSubMenuMenuItem) => void,
): void {
  const cutoffMenu = buildChoiceSubMenu(
    "Depth Cutoff",
    "view-reveal-symbolic",
    BG_BLUR_CUTOFFS,
    params.threshold_meters ?? "2.5",
    (id) => onApply(withParam(active, "threshold_meters", id)),
  );
  registerSubMenu(cutoffMenu);
  section.addMenuItem(cutoffMenu);

  if (active.id === "background-replace") {
    const backdropMenu = buildChoiceSubMenu(
      "Backdrop",
      "image-x-generic-symbolic",
      BG_BACKDROPS,
      params.background ?? "gradient",
      (id) => onApply(withParam(active, "background", id)),
    );
    registerSubMenu(backdropMenu);
    section.addMenuItem(backdropMenu);
  }
}

export function populateEffectOptions(
  section: PopupMenu.PopupMenuSection,
  activeEffect: EffectSettings,
  onApply: (next: EffectSettings) => void,
  registerSubMenu: (menu: PopupMenu.PopupSubMenuMenuItem) => void,
): void {
  section.removeAll();
  const params = activeEffect.parameters ?? {};

  if (activeEffect.id === "depth-map") {
    addDepthMapOptions(section, activeEffect, onApply, registerSubMenu);
  } else if (activeEffect.id === "depth-of-field") {
    addDofOptions(section, activeEffect, params, onApply, registerSubMenu);
  } else if (
    activeEffect.id === "background-blur" ||
    activeEffect.id === "background-replace"
  ) {
    addBackgroundOptions(
      section,
      activeEffect,
      params,
      onApply,
      registerSubMenu,
    );
  } else if (activeEffect.id === "split-view") {
    const colormapMenu = buildChoiceSubMenu(
      "Colour Map",
      "color-select-symbolic",
      COLORMAPS,
      params.colormap ?? "turbo",
      (id) => onApply(withParam(activeEffect, "colormap", id)),
    );
    registerSubMenu(colormapMenu);
    section.addMenuItem(colormapMenu);
  }
}
