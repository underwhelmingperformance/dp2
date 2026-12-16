// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// GNOME Shell's QuickMenuToggle has a `menu-button-accessible-name` property,
// which `@girs/gnome-shell` 51.0.1 does not declare.
declare module "@girs/gnome-shell/ui/quickSettings" {
  namespace QuickMenuToggle {
    interface ConstructorProps {
      menuButtonAccessibleName: string;
    }
  }
}

export {};
