// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Writes the GNOME Shell extension's wire schemas to the given file.

use std::{path::PathBuf, process::ExitCode};

use clap::Parser;
use tracing::error;

/// Generates the extension's wire schemas from the dp2 Varlink interface.
#[derive(Debug, Parser)]
struct Args {
    /// The TypeScript module to write.
    output: PathBuf,
}

/// Why the schemas could not be written.
#[derive(Debug, thiserror::Error)]
enum GenerateError {
    #[error(transparent)]
    Render(#[from] dp2_wire_ts::RenderError),
    #[error("could not write {}", path.display())]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

fn generate(args: &Args) -> Result<(), GenerateError> {
    let module = dp2_wire_ts::render(dp2_varlink::interface_description())?;
    let write = |source| GenerateError::Write {
        path: args.output.clone(),
        source,
    };
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent).map_err(write)?;
    }
    std::fs::write(&args.output, module).map_err(write)
}

fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    match generate(&Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(error = %err, "could not generate the wire schemas");
            ExitCode::FAILURE
        }
    }
}
