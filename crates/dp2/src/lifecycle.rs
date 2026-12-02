// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    io, process,
    sync::mpsc,
    thread::{self, JoinHandle},
    time::Duration,
};

use dp2_core::SourceStop;
use tokio::{
    runtime::{Builder, Runtime},
    signal::unix::{Signal, SignalKind, signal},
    sync::oneshot,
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
        let shutdown = SourceStop::new();
        let (ready, readiness) = oneshot::channel();
        let (finished, drained) = oneshot::channel();
        let (started, initialised) = mpsc::sync_channel(1);
        let monitor_shutdown = shutdown.clone();
        let monitor = thread::Builder::new()
            .name("dp2-shutdown".into())
            .spawn(move || match signal_runtime() {
                Ok((runtime, interrupt, terminate)) => {
                    let _ = started.send(Ok(()));
                    runtime.block_on(monitor(
                        monitor_shutdown,
                        interrupt,
                        terminate,
                        readiness,
                        drained,
                    ));
                }
                Err(err) => {
                    let _ = started.send(Err(err));
                }
            })?;
        initialised.recv().map_err(io::Error::other)??;
        Ok((
            Self {
                shutdown,
                finished,
                monitor,
            },
            ready,
        ))
    }

    pub(crate) fn finish(self) -> io::Result<()> {
        let _ = self.finished.send(());
        self.monitor
            .join()
            .map_err(|_| io::Error::other("the shutdown monitor terminated unexpectedly"))
    }
}

fn signal_runtime() -> io::Result<(Runtime, Signal, Signal)> {
    let runtime = Builder::new_current_thread().enable_all().build()?;
    let (interrupt, terminate) = {
        let _entered = runtime.enter();
        (
            signal(SignalKind::interrupt())?,
            signal(SignalKind::terminate())?,
        )
    };
    Ok((runtime, interrupt, terminate))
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
    // Stop callbacks can call into the same drivers as the daemon.
    let request = tokio::task::spawn_blocking(move || shutdown.request());
    let cleanup = async {
        let (_, requested) = tokio::join!(drained, request);
        if let Err(err) = requested {
            error!(error = %err, "a shutdown callback failed");
        }
    };

    let status = tokio::select! {
        biased;
        _ = interrupt.recv() => {
            warn!("received another shutdown signal");
            0
        }
        _ = terminate.recv() => {
            warn!("received another shutdown signal");
            0
        }
        () = deadline => {
            error!(?SHUTDOWN_LIMIT, "the daemon exceeded its shutdown deadline");
            1
        }
        () = cleanup => return,
    };
    process::exit(status);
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
