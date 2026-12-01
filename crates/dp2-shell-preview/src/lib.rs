// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! PipeWire preview textures for the GNOME Shell extension.

#[cfg(any(target_os = "linux", test))]
mod layout;

#[cfg(target_os = "linux")]
mod bindings;
#[cfg(target_os = "linux")]
mod pipewire;
#[cfg(target_os = "linux")]
mod preview;
#[cfg(target_os = "linux")]
mod texture;
