// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Serves local model files the way the Hugging Face Hub does, for the NixOS
//! VM tests.

use std::{net::SocketAddr, path::PathBuf, process::ExitCode, sync::Arc};

use clap::Parser;
use dp2_test_hub::{HostedFile, TestHub, parse_hosted_file};
use tokio::net::TcpListener;
use tracing::{error, info};

/// Hugging Face Hub stand-in for dp2 tests.
#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1:8088")]
    listen: SocketAddr,

    /// File to serve, as `OWNER/NAME:PATH=FILE`. May be repeated.
    #[arg(long = "file", value_parser = parse_hosted_file)]
    files: Vec<(String, String, PathBuf)>,

    /// File containing the mode: normal, slow, corrupt, offline or interrupted.
    #[arg(long)]
    mode_file: Option<PathBuf>,

    /// Download rate in bytes per second.
    #[arg(long, default_value_t = 32 * 1024 * 1024)]
    rate: u64,

    /// Download rate in bytes per second in the slow mode.
    #[arg(long, default_value_t = 4 * 1024 * 1024)]
    slow_rate: u64,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    match run(Args::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(error = %err, "test hub failed");
            ExitCode::FAILURE
        }
    }
}

async fn run(args: Args) -> std::io::Result<()> {
    let mut hub = TestHub::new(args.rate, args.slow_rate);
    if let Some(mode_file) = args.mode_file {
        hub = hub.with_mode_file(mode_file);
    }
    for (repository, path, file) in args.files {
        let hosted = HostedFile::open(&file)?;
        info!(%repository, %path, sha256 = %hosted.sha256, size = hosted.size, "hosting file");
        hub.host(&repository, &path, hosted);
    }

    let listener = TcpListener::bind(args.listen).await?;
    info!(address = %args.listen, "test hub listening");
    Arc::new(hub).serve(listener).await
}
