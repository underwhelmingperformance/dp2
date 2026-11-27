// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{io, process, time::Duration};

use dp2_core::SourceStop;
use tokio::{
    signal::unix::{Signal, SignalKind, signal},
    sync::oneshot,
    task::JoinHandle,
};
use tracing::{error, info, warn};

const SHUTDOWN_LIMIT: Duration = Duration::from_secs(5);

pub(crate) struct Lifecycle {
    pub(crate) shutdown: SourceStop,
    finished: oneshot::Sender<()>,
    monitor: JoinHandle<()>,
}

impl Lifecycle {
    pub(crate) fn start() -> io::Result<(Self, oneshot::Sender<()>)> {
        let interrupt = signal(SignalKind::interrupt())?;
        let terminate = signal(SignalKind::terminate())?;
        let shutdown = SourceStop::new();
        let (ready, readiness) = oneshot::channel();
        let (finished, drained) = oneshot::channel();
        let monitor = tokio::spawn(monitor(
            shutdown.clone(),
            interrupt,
            terminate,
            readiness,
            drained,
        ));
        Ok((
            Self {
                shutdown,
                finished,
                monitor,
            },
            ready,
        ))
    }

    pub(crate) async fn finish(self) {
        let _ = self.finished.send(());
        let _ = self.monitor.await;
    }
}

async fn monitor(
    shutdown: SourceStop,
    mut interrupt: Signal,
    mut terminate: Signal,
    mut readiness: oneshot::Receiver<()>,
    mut drained: oneshot::Receiver<()>,
) {
    let mut announced = false;
    loop {
        tokio::select! {
            biased;
            () = shutdown.requested() => break,
            _ = interrupt.recv() => break,
            _ = terminate.recv() => break,
            _ = &mut drained => return,
            ready = &mut readiness, if !announced => {
                announced = true;
                if ready.is_ok() {
                    notify(b"READY=1");
                }
            }
        }
    }
    let deadline = tokio::time::sleep(SHUTDOWN_LIMIT);
    notify(b"STOPPING=1");
    info!("stopping the daemon");
    shutdown.request();

    tokio::select! {
        biased;
        _ = interrupt.recv() => warn!("received another shutdown signal"),
        _ = terminate.recv() => warn!("received another shutdown signal"),
        () = deadline => error!(?SHUTDOWN_LIMIT, "the daemon exceeded its shutdown deadline"),
        _ = drained => return,
    }
    process::exit(0);
}

fn notify(message: &[u8]) {
    if let Err(err) = send_notification(message) {
        warn!(error = %err, "could not notify the service manager");
    }
}

#[cfg(target_os = "linux")]
fn send_notification(message: &[u8]) -> io::Result<()> {
    use std::os::{
        linux::net::SocketAddrExt,
        unix::{
            ffi::OsStrExt,
            net::{SocketAddr, UnixDatagram},
        },
    };

    let Some(path) = std::env::var_os("NOTIFY_SOCKET") else {
        return Ok(());
    };
    let address = match path.as_bytes().strip_prefix(b"@") {
        Some(name) => SocketAddr::from_abstract_name(name)?,
        None => SocketAddr::from_pathname(path)?,
    };
    let socket = UnixDatagram::unbound()?;
    socket.set_nonblocking(true)?;
    socket.send_to_addr(message, &address)?;
    Ok(())
}

#[cfg(not(target_os = "linux"))]
#[expect(clippy::unnecessary_wraps, reason = "matches the Linux implementation")]
fn send_notification(_message: &[u8]) -> io::Result<()> {
    Ok(())
}
