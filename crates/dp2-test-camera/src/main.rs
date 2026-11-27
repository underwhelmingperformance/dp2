// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Runs a PipeWire camera whose buffers are udmabuf DMA-BUFs.

use std::num::NonZeroU32;

use clap::Parser;
use dp2_test_camera::{CameraConfig, CameraError, CameraFormat, ColourBars, run};

#[derive(Debug, Parser)]
#[command(about)]
struct Args {
    /// The PipeWire node's name.
    #[arg(long, default_value = "dp2-test-camera")]
    node_name: String,
    /// The frame width in pixels.
    #[arg(long, default_value = "320")]
    width: NonZeroU32,
    /// The frame height in pixels.
    #[arg(long, default_value = "180")]
    height: NonZeroU32,
    /// The number of frames each second.
    #[arg(long, default_value = "30")]
    frames_per_second: NonZeroU32,
    /// How the camera sends its frames.
    #[arg(long, value_enum, default_value_t = CameraFormat::Bgra)]
    format: CameraFormat,
}

fn main() -> Result<(), CameraError> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = Args::parse();
    run(&CameraConfig {
        node_name: args.node_name,
        bars: ColourBars::new(args.width.get(), args.height.get()),
        format: args.format,
        frames_per_second: args.frames_per_second,
    })
}
