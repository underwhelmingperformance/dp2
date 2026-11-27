// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{os::fd::OwnedFd, sync::OnceLock, time::Duration};

use futures_util::StreamExt;
use rustix::process::{Pid, PidfdFlags, pidfd_open};
use tracing::{debug, info, warn};
use zbus::{Connection, OwnedObjectPath, Variant, proxy};

#[proxy(
    interface = "org.freedesktop.systemd1.Manager",
    default_service = "org.freedesktop.systemd1",
    default_path = "/org/freedesktop/systemd1"
)]
trait Manager {
    fn subscribe(&self) -> zbus::Result<()>;

    fn start_transient_unit(
        &self,
        name: &str,
        mode: &str,
        properties: &[(&str, Variant<'_>)],
        aux: &[(&str, &[(&str, Variant<'_>)])],
    ) -> zbus::Result<OwnedObjectPath>;

    #[zbus(signal)]
    fn job_removed(
        &self,
        id: u32,
        job: OwnedObjectPath,
        unit: String,
        result: String,
    ) -> zbus::Result<()>;
}

/// How long the service manager may take to start a scope.
const START_TIMEOUT: Duration = Duration::from_secs(5);

/// Why an inference process stayed in the daemon's cgroup.
#[derive(Debug, thiserror::Error)]
enum ScopeError {
    #[error("could not open a pidfd for the inference process: {0}")]
    Pidfd(#[from] rustix::io::Errno),
    #[error("the inference process has no valid process ID")]
    NoPid,
    #[error("could not ask the service manager for a scope: {0}")]
    Bus(#[from] zbus::Error),
    #[error("the service manager's job for the scope ended with {result:?}")]
    JobFailed { result: String },
    #[error("the service manager did not start the scope within {START_TIMEOUT:?}")]
    Timeout,
}

/// The slice of this process's systemd user service, read from a line of
/// `/proc/self/cgroup`, or `None` when no user service manager runs this
/// process.
#[expect(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "these are systemd unit name suffixes, which systemd matches case-sensitively"
)]
fn user_service_slice(cgroup: &str) -> Option<&str> {
    let mut components = cgroup.split('/');
    components
        .by_ref()
        .find(|component| component.starts_with("user@") && component.ends_with(".service"))?;
    let below_manager: Vec<&str> = components.collect();
    let (unit, parents) = below_manager.split_last()?;
    if !unit.ends_with(".service") {
        return None;
    }
    parents
        .last()
        .copied()
        .filter(|parent| parent.ends_with(".slice"))
}

/// The slice for inference scopes, or `None` when the daemon does not run as
/// a systemd user service, as with `dp2 run` in a terminal.
fn daemon_slice() -> Option<&'static str> {
    static SLICE: OnceLock<Option<String>> = OnceLock::new();
    SLICE
        .get_or_init(|| {
            std::env::var_os("INVOCATION_ID")?;
            let cgroups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
            cgroups
                .lines()
                .find_map(|line| line.strip_prefix("0::"))
                .and_then(user_service_slice)
                .map(str::to_owned)
        })
        .as_deref()
}

/// Puts the inference process `pid` in a transient scope unit of its own,
/// when the daemon runs as a systemd user service. The kernel or
/// systemd-oomd can then kill the process alone, and `OOMPolicy=continue`
/// keeps that from stopping the daemon. A process that cannot be placed stays
/// in the daemon's cgroup.
pub(super) async fn place(pid: u32) {
    let Some(slice) = daemon_slice() else {
        debug!(
            "the daemon is not a systemd user service, so the inference process keeps its cgroup"
        );
        return;
    };
    let name = format!("dp2-infer-{pid}.scope");
    match start_scope(&name, pid, slice).await {
        Ok(()) => info!(unit = %name, "started a scope for the inference process"),
        Err(err) => {
            warn!(unit = %name, error = %err, "the inference process keeps the daemon's cgroup");
        }
    }
}

async fn start_scope(name: &str, pid: u32, slice: &str) -> Result<(), ScopeError> {
    let pid = i32::try_from(pid)
        .ok()
        .and_then(Pid::from_raw)
        .ok_or(ScopeError::NoPid)?;
    let pidfd: OwnedFd = pidfd_open(pid, PidfdFlags::empty())?;
    let connection = Connection::session().await?;
    let manager = ManagerProxy::new(&connection).await?;
    manager.subscribe().await?;
    let mut removed = manager.receive_job_removed().await?;

    let properties = [
        ("Description", Variant::from("dp2 inference process")),
        ("Slice", Variant::from(slice)),
        ("PIDFDs", Variant::from(vec![zbus::Fd::from(&pidfd)])),
        ("OOMPolicy", Variant::from("continue")),
        ("CollectMode", Variant::from("inactive-or-failed")),
    ];
    let job = manager
        .start_transient_unit(name, "fail", &properties, &[])
        .await?;

    let finished = async {
        while let Some(signal) = removed.next().await {
            let args = signal.args()?;
            if args.job == job {
                return Ok(args.result);
            }
        }
        Err(ScopeError::Timeout)
    };
    let result = tokio::time::timeout(START_TIMEOUT, finished)
        .await
        .map_err(|_| ScopeError::Timeout)??;
    if result != "done" {
        return Err(ScopeError::JobFailed { result });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::user_service_slice;

    #[rstest]
    #[case::a_user_service(
        "/user.slice/user-1000.slice/user@1000.service/app.slice/dp2.service",
        Some("app.slice")
    )]
    #[case::a_nested_user_slice(
        "/user.slice/user-1000.slice/user@1000.service/app.slice/app-dp2.slice/dp2.service",
        Some("app-dp2.slice")
    )]
    #[case::a_login_session("/user.slice/user-1000.slice/session-320.scope", None)]
    #[case::a_system_service("/system.slice/dp2.service", None)]
    #[case::the_user_manager_itself(
        "/user.slice/user-1000.slice/user@1000.service/init.scope",
        None
    )]
    fn the_slice_comes_from_the_user_service(#[case] cgroup: &str, #[case] slice: Option<&str>) {
        assert_eq!(user_service_slice(cgroup), slice);
    }
}
