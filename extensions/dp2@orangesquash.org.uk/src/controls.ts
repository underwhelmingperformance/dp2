// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

import * as PopupMenu from "resource:///org/gnome/shell/ui/popupMenu.js";

import { parameterValue, withParameter } from "./effectParameters.js";
import type {
  EffectInfo,
  EffectParameter,
  EffectSettings,
  ParameterChoice,
} from "./types.js";

/** Builds a submenu that offers the choices of a parameter. */
function buildChoiceSubMenu(
  title: string,
  choices: readonly ParameterChoice[],
  activeValue: string,
  onSelect: (value: string) => void,
): PopupMenu.PopupSubMenuMenuItem {
  const activeChoice = choices.find((choice) => choice.value === activeValue);
  const label = activeChoice ? `${title}: ${activeChoice.label}` : title;
  const subMenu = new PopupMenu.PopupSubMenuMenuItem(label, false);

  for (const choice of choices) {
    const item = new PopupMenu.PopupMenuItem(choice.label);
    item.setOrnament(
      choice.value === activeValue
        ? PopupMenu.Ornament.CHECK
        : PopupMenu.Ornament.NONE,
    );
    item.connect("activate", () => onSelect(choice.value));
    subMenu.menu.addMenuItem(item);
  }

  return subMenu;
}

/** Adds a switch for a toggle parameter of the active effect. */
function buildToggle(
  parameter: EffectParameter,
  active: EffectSettings,
  onApply: (next: EffectSettings) => void,
): PopupMenu.PopupSwitchMenuItem {
  const item = new PopupMenu.PopupSwitchMenuItem(
    parameter.label,
    parameterValue(active, parameter) === "true",
  );
  item.connect("toggled", (_item, state) => {
    onApply(withParameter(active, parameter, String(state)));
  });
  return item;
}

/**
 * Fills `section` with a submenu or a switch for each parameter of the
 * active effect, as `effect` describes them.
 */
export function populateEffectOptions(
  section: PopupMenu.PopupMenuSection,
  active: EffectSettings,
  effect: EffectInfo | undefined,
  onApply: (next: EffectSettings) => void,
): void {
  section.removeAll();
  for (const parameter of effect?.parameters ?? []) {
    if (parameter.kind === "toggle") {
      section.addMenuItem(buildToggle(parameter, active, onApply));
      continue;
    }
    section.addMenuItem(
      buildChoiceSubMenu(
        parameter.label,
        parameter.choices,
        parameterValue(active, parameter),
        (value) => onApply(withParameter(active, parameter, value)),
      ),
    );
  }
}
