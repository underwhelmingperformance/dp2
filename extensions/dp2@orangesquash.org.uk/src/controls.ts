// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import type { ChoiceOption, EffectSettings } from "./types.js";

interface ParamMenuSpec {
  title: string;
  iconName: string;
  key: string;
  defaultId: string;
  options: readonly ChoiceOption[];
}

const COLORMAPS: readonly ChoiceOption[] = [
  { id: "turbo", label: "Turbo" },
  { id: "viridis", label: "Viridis" },
  { id: "magma", label: "Magma" },
  { id: "grayscale", label: "Greyscale" },
];

const BLUR_STRENGTHS: readonly ChoiceOption[] = [
  { id: "5", label: "Soft" },
  { id: "10", label: "Medium" },
  { id: "16", label: "Strong" },
];

const CUTOFF_DISTANCES: readonly ChoiceOption[] = [
  { id: "auto", label: "Auto" },
  { id: "1.5", label: "1.5 m" },
  { id: "2.5", label: "2.5 m" },
  { id: "4.0", label: "4.0 m" },
];

const EFFECT_PARAM_SPECS: Readonly<Record<string, readonly ParamMenuSpec[]>> = {
  "depth-of-field": [
    {
      title: "Blur Strength",
      iconName: "camera-photo-symbolic",
      key: "blur_radius",
      defaultId: "10",
      options: BLUR_STRENGTHS,
    },
    {
      title: "Focus Distance",
      iconName: "find-location-symbolic",
      key: "focus_meters",
      defaultId: "auto",
      options: [
        { id: "auto", label: "Auto" },
        { id: "1.0", label: "Near" },
        { id: "2.5", label: "Mid" },
        { id: "5.0", label: "Far" },
      ],
    },
  ],
  "background-blur": [
    {
      title: "Depth Cutoff",
      iconName: "view-reveal-symbolic",
      key: "threshold_meters",
      defaultId: "auto",
      options: CUTOFF_DISTANCES,
    },
    {
      title: "Blur Strength",
      iconName: "camera-photo-symbolic",
      key: "blur_radius",
      defaultId: "10",
      options: BLUR_STRENGTHS,
    },
  ],
  "background-replace": [
    {
      title: "Backdrop",
      iconName: "image-x-generic-symbolic",
      key: "background",
      defaultId: "gradient",
      options: [
        { id: "gradient", label: "Sunset" },
        { id: "#1b3a57", label: "Studio" },
        { id: "#1f2428", label: "Dark" },
        { id: "#00b140", label: "Chroma Key" },
      ],
    },
    {
      title: "Depth Cutoff",
      iconName: "view-reveal-symbolic",
      key: "threshold_meters",
      defaultId: "auto",
      options: CUTOFF_DISTANCES,
    },
  ],
  "colour-pop": [
    {
      title: "Background",
      iconName: "applications-graphics-symbolic",
      key: "style",
      defaultId: "monochrome",
      options: [
        { id: "monochrome", label: "Monochrome" },
        { id: "sepia", label: "Sepia" },
        { id: "dimmed", label: "Dimmed" },
      ],
    },
    {
      title: "Depth Cutoff",
      iconName: "view-reveal-symbolic",
      key: "threshold_meters",
      defaultId: "auto",
      options: CUTOFF_DISTANCES,
    },
  ],
  "depth-fog": [
    {
      title: "Fog Tint",
      iconName: "weather-fog-symbolic",
      key: "tint",
      defaultId: "mist",
      options: [
        { id: "mist", label: "Mist" },
        { id: "golden", label: "Golden Hour" },
        { id: "cyber", label: "Cyber" },
      ],
    },
    {
      title: "Density",
      iconName: "view-reveal-symbolic",
      key: "density",
      defaultId: "medium",
      options: [
        { id: "light", label: "Light" },
        { id: "medium", label: "Medium" },
        { id: "heavy", label: "Heavy" },
      ],
    },
  ],
  "depth-contours": [
    {
      title: "Style",
      iconName: "find-location-symbolic",
      key: "style",
      defaultId: "overlay",
      options: [
        { id: "overlay", label: "Overlay" },
        { id: "lidar", label: "Lidar Dark" },
        { id: "blueprint", label: "Blueprint" },
      ],
    },
    {
      title: "Spacing",
      iconName: "view-grid-symbolic",
      key: "spacing",
      defaultId: "medium",
      options: [
        { id: "fine", label: "Fine" },
        { id: "medium", label: "Medium" },
        { id: "wide", label: "Wide" },
      ],
    },
  ],
  "depth-relight": [
    {
      title: "Lighting",
      iconName: "display-brightness-symbolic",
      key: "preset",
      defaultId: "neon",
      options: [
        { id: "neon", label: "Neon" },
        { id: "studio", label: "Studio" },
        { id: "warm-rim", label: "Warm Rim" },
        { id: "noir", label: "Noir" },
      ],
    },
  ],
  "anaglyph-3d": [
    {
      title: "3D Depth",
      iconName: "video-display-symbolic",
      key: "strength",
      defaultId: "medium",
      options: [
        { id: "subtle", label: "Subtle" },
        { id: "medium", label: "Medium" },
        { id: "strong", label: "Strong" },
      ],
    },
  ],
  "split-view": [
    {
      title: "Colour Map",
      iconName: "color-select-symbolic",
      key: "colormap",
      defaultId: "turbo",
      options: COLORMAPS,
    },
  ],
};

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

function addDepthMapOptions(
  section: PopupMenu.PopupMenuSection,
  active: EffectSettings,
  onApply: (next: EffectSettings) => void,
  registerSubMenu: (menu: PopupMenu.PopupSubMenuMenuItem) => void,
): void {
  const colormapMenu = buildChoiceSubMenu(
    "Colour Map",
    "color-select-symbolic",
    COLORMAPS,
    active.colormap ?? "turbo",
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

export function populateEffectOptions(
  section: PopupMenu.PopupMenuSection,
  activeEffect: EffectSettings,
  onApply: (next: EffectSettings) => void,
  registerSubMenu: (menu: PopupMenu.PopupSubMenuMenuItem) => void,
): void {
  section.removeAll();
  if (activeEffect.id === "depth-map") {
    addDepthMapOptions(section, activeEffect, onApply, registerSubMenu);
    return;
  }

  const specs = EFFECT_PARAM_SPECS[activeEffect.id];
  if (!specs) {
    return;
  }

  const params = activeEffect.parameters ?? {};
  for (const spec of specs) {
    const subMenu = buildChoiceSubMenu(
      spec.title,
      spec.iconName,
      spec.options,
      params[spec.key] ?? spec.defaultId,
      (id) =>
        onApply({
          ...activeEffect,
          parameters: { ...activeEffect.parameters, [spec.key]: id },
        }),
    );
    registerSubMenu(subMenu);
    section.addMenuItem(subMenu);
  }
}
