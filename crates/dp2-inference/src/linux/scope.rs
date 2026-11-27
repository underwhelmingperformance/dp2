// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    os::fd::OwnedFd,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};

use futures_util::StreamExt;
use rustix::process::{Pid, PidfdFlags, pidfd_open};
use tracing::{debug, info, warn};
use zbus::{Connection, OwnedObjectPath, Variant, proxy};

use crate::ChildMemoryMax;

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

    fn stop_unit(&self, name: &str, mode: &str) -> zbus::Result<OwnedObjectPath>;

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

#[derive(Debug, PartialEq, Eq)]
struct UserService<'a> {
    unit: &'a str,
    slice_prefix: &'a str,
    parent_cgroup: &'a str,
}

fn user_service(cgroup: &str) -> Option<UserService<'_>> {
    let (parent_cgroup, unit) = cgroup.rsplit_once('/')?;
    let (_, slice) = parent_cgroup.rsplit_once('/')?;
    let slice_prefix = slice.strip_suffix(".slice")?;
    if !unit.ends_with(".service")
        || !parent_cgroup
            .split('/')
            .any(|part| part.starts_with("user@") && part.ends_with(".service"))
    {
        return None;
    }
    Some(UserService {
        unit,
        slice_prefix,
        parent_cgroup,
    })
}

fn daemon_service() -> Option<UserService<'static>> {
    static CGROUP: OnceLock<Option<String>> = OnceLock::new();
    CGROUP
        .get_or_init(|| {
            std::env::var_os("INVOCATION_ID")?;
            let cgroups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
            cgroups
                .lines()
                .find_map(|line| line.strip_prefix("0::"))
                .map(str::to_owned)
        })
        .as_deref()
        .and_then(user_service)
}

pub(super) struct Scope {
    slice: String,
    events: PathBuf,
}

impl Scope {
    pub(super) fn oom_killed(&self) -> bool {
        std::fs::read_to_string(&self.events)
            .ok()
            .and_then(|events| oom_kills(&events))
            .is_some_and(|kills| kills > 0)
    }

    pub(super) async fn stop(&self) {
        stop_slice(&self.slice).await;
    }
}

fn oom_kills(events: &str) -> Option<u64> {
    events
        .lines()
        .find_map(|line| line.strip_prefix("oom_kill "))?
        .parse()
        .ok()
}

pub(super) async fn place(pid: u32, memory_max: ChildMemoryMax) -> Option<Scope> {
    let Some(service) = daemon_service() else {
        debug!(
            "the daemon is not a systemd user service, so the inference process keeps its cgroup"
        );
        return None;
    };
    let name = format!("dp2-infer-{pid}.scope");
    let parent = service.slice_prefix;
    let slice = format!("{parent}-dp2_infer_{pid}.slice");
    match start_scope(&name, pid, &service, &slice, memory_max).await {
        Ok(()) => {
            info!(unit = %name, %memory_max, "started a scope for the inference process");
            // systemd can remove the scope before the daemon sees the socket
            // close. The parent slice's counter includes the scope's OOM kills.
            let events = Path::new("/sys/fs/cgroup")
                .join(service.parent_cgroup.trim_start_matches('/'))
                .join(&slice)
                .join("memory.events");
            Some(Scope { slice, events })
        }
        Err(err) => {
            warn!(unit = %name, error = %err, "could not start a scope for the inference process");
            None
        }
    }
}

async fn stop_slice(slice: &str) {
    let stop = async {
        let connection = Connection::session().await?;
        ManagerProxy::new(&connection)
            .await?
            .stop_unit(slice, "replace")
            .await
    };

    match tokio::time::timeout(START_TIMEOUT, stop).await {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => debug!(unit = %slice, error = %err, "could not stop the inference slice"),
        Err(err) => warn!(unit = %slice, error = %err, "could not stop the inference slice"),
    }
}

async fn start_scope(
    name: &str,
    pid: u32,
    service: &UserService<'_>,
    slice: &str,
    memory_max: ChildMemoryMax,
) -> Result<(), ScopeError> {
    let pid = i32::try_from(pid)
        .ok()
        .and_then(Pid::from_raw)
        .ok_or(ScopeError::NoPid)?;
    let pidfd: OwnedFd = pidfd_open(pid, PidfdFlags::empty())?;
    let connection = Connection::session().await?;
    let manager = ManagerProxy::new(&connection).await?;
    manager.subscribe().await?;

    let slice_properties = [
        ("BindsTo", Variant::from(vec![service.unit])),
        ("CollectMode", Variant::from("inactive-or-failed")),
        ("MemoryAccounting", Variant::from(true)),
    ];
    start_unit(&manager, slice, &slice_properties).await?;
    let properties = [
        ("Description", Variant::from("dp2 inference process")),
        ("Slice", Variant::from(slice)),
        ("PIDFDs", Variant::from(vec![zbus::Fd::from(&pidfd)])),
        ("OOMPolicy", Variant::from("continue")),
        ("CollectMode", Variant::from("inactive-or-failed")),
        ("MemoryMax", Variant::from(memory_max.systemd_value())),
    ];
    let started = start_unit(&manager, name, &properties).await;
    if started.is_err() {
        stop_slice(slice).await;
    }
    started
}

async fn start_unit(
    manager: &ManagerProxy<'_>,
    name: &str,
    properties: &[(&str, Variant<'_>)],
) -> Result<(), ScopeError> {
    let mut removed = manager.receive_job_removed().await?;
    let job = manager
        .start_transient_unit(name, "fail", properties, &[])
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

    use super::{UserService, oom_kills, user_service};

    #[rstest]
    #[case::below_the_limit("max 0\noom 0\noom_kill 0\n", Some(0))]
    #[case::failed_allocation("max 2\noom 1\noom_kill 0\n", Some(0))]
    #[case::killed("max 7\noom 1\noom_kill 1\noom_group_kill 0\n", Some(1))]
    #[case::unavailable("oom 1\n", None)]
    fn counts_only_oom_kills(#[case] events: &str, #[case] expected: Option<u64>) {
        assert_eq!(oom_kills(events), expected);
    }

    #[rstest]
    #[case::a_user_service(
        "/user.slice/user-1000.slice/user@1000.service/app.slice/dp2.service",
        Some(UserService {
            unit: "dp2.service",
            slice_prefix: "app",
            parent_cgroup: "/user.slice/user-1000.slice/user@1000.service/app.slice",
        })
    )]
    #[case::a_nested_user_slice(
        "/user.slice/user-1000.slice/user@1000.service/app.slice/app-dp2.slice/dp2.service",
        Some(UserService {
            unit: "dp2.service",
            slice_prefix: "app-dp2",
            parent_cgroup: "/user.slice/user-1000.slice/user@1000.service/app.slice/app-dp2.slice",
        })
    )]
    #[case::a_login_session("/user.slice/user-1000.slice/session-320.scope", None)]
    #[case::a_system_service("/system.slice/dp2.service", None)]
    #[case::the_user_manager_itself(
        "/user.slice/user-1000.slice/user@1000.service/init.scope",
        None
    )]
    fn the_slice_comes_from_the_user_service(
        #[case] cgroup: &str,
        #[case] service: Option<UserService<'_>>,
    ) {
        assert_eq!(user_service(cgroup), service);
    }
}
