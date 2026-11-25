// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Renders the dp2 Varlink interface as the GNOME Shell extension's module of
//! wire schemas, so the extension decodes replies exactly as the daemon
//! describes them.

mod brands;
mod render;

pub use render::{RenderError, render};
