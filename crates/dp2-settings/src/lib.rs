// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The Depth Camera settings application. The state, the commands and the
//! rules that decide what the pages show are plain Rust, and the GTK
//! interface, which needs Linux, renders them.

#[cfg(target_os = "linux")]
mod command;
#[cfg(any(target_os = "linux", test))]
mod effects;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(any(target_os = "linux", test))]
mod models;
#[cfg(any(target_os = "linux", test))]
mod performance;
#[cfg(any(target_os = "linux", test))]
mod state;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod translations;

#[cfg(target_os = "linux")]
pub use linux::run;
