// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The Depth Camera settings application. The state, the commands and the
//! rules that decide what the pages show are plain Rust, and the GTK
//! interface, which needs Linux, renders them.

mod command;
mod effects;
#[cfg(target_os = "linux")]
mod linux;
mod models;
mod performance;
mod state;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod translations;

pub use command::Command;
pub use effects::{EffectGroupView, effect_groups, parameter_value, with_parameter};
#[cfg(target_os = "linux")]
pub use linux::run;
pub use models::{ModelFile, ModelSize, ModelsView, SizeRow, SizeState, SteadySwitch};
pub use performance::{PerformanceAction, PerformanceHint, PerformanceProblem, PerformanceWarning};
pub use state::{Change, Connection, Event, SettingsState};
