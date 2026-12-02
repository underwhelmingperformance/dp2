// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Application wiring and command-line interface for `dp2`.

mod app;
mod cli;
mod error;
mod lifecycle;
mod observability;
#[cfg(target_os = "linux")]
mod outcomes;
mod settings;

pub use app::{entry, run_command, run_pipeline_with_varlink};
pub use cli::{
    Cli, Command, CustomEffectArgs, DepthMapEffectArgs, DepthRangeArgs, DownloadsArg,
    EffectPresetArg, ExtraModel, ExtraModelError, GpuArg, MotionCompensationArg, ParameterArgError,
    PixelFormatArg, RunArgs, SetEffectCommand, SocketArgs, StandbyAfter, StandbyAfterError,
    StartupSource, default_varlink_socket,
};
pub use error::{AppError, RefreshFailure};
pub use observability::init_tracing;
