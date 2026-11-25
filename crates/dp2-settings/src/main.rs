// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Starts the Depth Camera settings application.

#[cfg(target_os = "linux")]
fn main() -> impl std::process::Termination {
    dp2_settings::run()
}

#[cfg(not(target_os = "linux"))]
fn main() -> std::process::ExitCode {
    tracing_subscriber::fmt().init();
    tracing::error!("the Depth Camera settings need Linux, where the daemon runs");
    std::process::ExitCode::FAILURE
}
