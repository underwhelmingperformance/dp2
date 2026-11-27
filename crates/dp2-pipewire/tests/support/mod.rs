// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    io::{BufRead, BufReader},
    os::{fd::OwnedFd, unix::net::UnixListener},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};

/// Turns off WirePlumber's device monitors, so the tests see only the nodes
/// that they create, and WirePlumber does not spend its start-up probing the
/// host's sound cards, cameras and Bluetooth adapters.
const WIREPLUMBER_CONFIG: &str = "wireplumber.profiles = {
  main = {
    monitor.alsa = disabled
    monitor.alsa-midi = disabled
    monitor.bluez = disabled
    monitor.bluez-midi = disabled
    monitor.v4l2 = disabled
    monitor.libcamera = disabled
  }
}
";

/// Kills the child process when dropped.
pub(crate) struct ChildGuard(pub(crate) Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A PipeWire daemon and WirePlumber that keep their socket, configuration and
/// state in one temporary directory, so they share nothing with the user's
/// session.
pub(crate) struct IsolatedPipeWire {
    _wireplumber: ChildGuard,
    _pipewire: ChildGuard,
    pub(crate) remote: PathBuf,
}

fn isolated(command: &str, dir: &Path) -> Command {
    let mut command = Command::new(command);
    command
        .env("XDG_RUNTIME_DIR", dir)
        .env("PIPEWIRE_RUNTIME_DIR", dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("XDG_STATE_HOME", dir.join("state"))
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    command
}

/// Runs `program` with `listener` as its first activation socket,
/// descriptor 3, as systemd passes one. Clients can connect to the socket
/// before the program is ready, so nothing waits for the socket to appear.
pub(crate) fn activated(
    program: &str,
    listener: UnixListener,
    runtime_dir: &Path,
) -> Result<Command, std::io::Error> {
    listener.set_nonblocking(true)?;
    let mut command = isolated("sh", runtime_dir);
    command
        .args([
            "-c",
            r#"LISTEN_PID=$$ exec "$0" "$@" 3<&0 0</dev/null"#,
            program,
        ])
        .env("LISTEN_FDS", "1")
        .stdin(OwnedFd::from(listener));
    Ok(command)
}

/// Starts PipeWire on a socket that the test binds first. PipeWire adopts an
/// inherited socket that is bound to its socket path, and clients can connect
/// before the daemon is ready, so nothing waits for the socket to appear.
pub(crate) fn start_pipewire(
    runtime_dir: &Path,
    remote_name: &str,
) -> Result<IsolatedPipeWire, Box<dyn std::error::Error>> {
    let socket = runtime_dir.join(remote_name);
    let listener = UnixListener::bind(&socket)?;
    // Activated services find their sockets from descriptor 3 on.
    let pipewire = ChildGuard(
        activated("pipewire", listener, runtime_dir)?
            .env("PIPEWIRE_CORE", remote_name)
            .spawn()?,
    );
    let config = runtime_dir.join("config/wireplumber/wireplumber.conf.d");
    std::fs::create_dir_all(&config)?;
    std::fs::write(config.join("90-dp2-tests.conf"), WIREPLUMBER_CONFIG)?;
    let wireplumber = ChildGuard(
        isolated("wireplumber", runtime_dir)
            .env("PIPEWIRE_REMOTE", remote_name)
            .spawn()?,
    );
    wait_for_wireplumber(runtime_dir, remote_name)?;
    Ok(IsolatedPipeWire {
        _wireplumber: wireplumber,
        _pipewire: pipewire,
        remote: socket,
    })
}

/// Waits until WirePlumber has created its `default` metadata, which it does
/// once it manages the graph. Until then, nothing links a capture stream to
/// its camera.
fn wait_for_wireplumber(
    runtime_dir: &Path,
    remote_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut monitor = ChildGuard(
        isolated("pw-metadata", runtime_dir)
            .env("PIPEWIRE_REMOTE", remote_name)
            .args(["--monitor", "--name", "default"])
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let stdout = monitor.0.stdout.take().ok_or("pw-metadata has no output")?;
    let (found_tx, found_rx) = mpsc::channel();
    thread::spawn(move || {
        let found = BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
            .any(|line| line.starts_with("Found \"default\" metadata"));
        let _ = found_tx.send(found);
    });
    match found_rx.recv_timeout(Duration::from_secs(15)) {
        Ok(true) => Ok(()),
        _ => Err("WirePlumber did not create its default metadata".into()),
    }
}
