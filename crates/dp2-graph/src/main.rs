// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Command-line access to `dp2_graph`.

use std::{
    io::Write,
    path::{Path, PathBuf},
};

use clap::{Parser, Subcommand};
use dp2_graph::{GraphError, Model, PatchGrid};

#[derive(Debug, Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Prints a model's inputs, outputs and operator counts.
    Inspect {
        /// The model file.
        model: PathBuf,
    },
    /// Prints each node's operator, name, inputs and outputs, in graph order.
    Nodes {
        /// The model file.
        model: PathBuf,
    },
    /// Writes the part of a model that computes the given outputs from the
    /// given inputs.
    Extract {
        /// The model file.
        model: PathBuf,
        /// Where to write the extracted model.
        output: PathBuf,
        /// A tensor that becomes an input of the extracted model.
        #[arg(long = "input", required = true)]
        inputs: Vec<String>,
        /// A tensor that becomes an output of the extracted model.
        #[arg(long = "output", required = true)]
        outputs: Vec<String>,
    },
    /// Writes a copy of a model that also returns intermediate tensors: the
    /// named ones and the outputs of every node with one of the given
    /// operators.
    Expose {
        /// The model file.
        model: PathBuf,
        /// Where to write the model.
        output: PathBuf,
        /// A tensor to return.
        #[arg(long = "tensor")]
        tensors: Vec<String>,
        /// An operator whose nodes' outputs to return.
        #[arg(long = "operator")]
        operators: Vec<String>,
    },
    /// Writes a copy of a model that computes in half precision, with
    /// single-precision inputs and outputs.
    Float16 {
        /// The model file.
        model: PathBuf,
        /// Where to write the converted model.
        output: PathBuf,
        /// An operator, or the name of a node, that stays single precision,
        /// with casts around it.
        #[arg(long = "single-precision")]
        single_precision: Vec<String>,
        /// An input or output that becomes half precision, with no cast,
        /// such as a streaming graph's state.
        #[arg(long = "half-precision")]
        half_precision: Vec<String>,
    },
    /// Writes a copy of a model for another grid of patches, such as 22
    /// rows of 40 for a 16:9 picture. Both numbers must be even.
    PatchGrid {
        /// The model file.
        model: PathBuf,
        /// Where to write the model.
        output: PathBuf,
        /// The number of patches from top to bottom.
        #[arg(long)]
        rows: u32,
        /// The number of patches from left to right.
        #[arg(long)]
        columns: u32,
    },
    /// Transposes constant Gemm weights for WebGPU.
    TransposeGemmWeights {
        /// The model file.
        model: PathBuf,
        /// Where to write the transformed model.
        output: PathBuf,
    },
    /// Fuses single-precision attention blocks for WebGPU.
    FuseWebgpuAttention {
        /// The model file.
        model: PathBuf,
        /// Where to write the transformed model.
        output: PathBuf,
        /// Insert masked keys for Dawn builds affected by the attention shader
        /// bug.
        #[arg(long)]
        pad_keys: bool,
    },
}

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn inspect(model: &Path, stdout: &mut impl Write) -> Result<(), CliError> {
    let model = Model::load(model)?;
    let (inputs, outputs) = model.interface()?;
    for input in inputs {
        writeln!(
            stdout,
            "input {} {} {:?}",
            input.name, input.element_type, input.shape
        )?;
    }
    for output in outputs {
        writeln!(
            stdout,
            "output {} {} {:?}",
            output.name, output.element_type, output.shape
        )?;
    }
    for (operator, count) in model.operator_counts()? {
        writeln!(stdout, "{operator} {count}")?;
    }
    let intermediate = model.intermediate_tensors()?;
    writeln!(stdout, "typed intermediate tensors: {}", intermediate.len())?;
    Ok(())
}

fn main() -> Result<(), CliError> {
    let mut stdout = std::io::stdout().lock();
    match Cli::parse().command {
        Command::Inspect { model } => inspect(&model, &mut stdout)?,
        Command::Nodes { model } => {
            for node in Model::load(&model)?.nodes()? {
                writeln!(
                    stdout,
                    "{} {} {:?} -> {:?}",
                    node.operator, node.name, node.inputs, node.outputs
                )?;
            }
        }
        Command::Extract {
            model,
            output,
            inputs,
            outputs,
        } => {
            let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let outputs: Vec<&str> = outputs.iter().map(String::as_str).collect();
            Model::load(&model)?
                .extract(&inputs, &outputs)?
                .save(&output)?;
        }
        Command::Expose {
            model,
            output,
            tensors,
            operators,
        } => {
            let model = Model::load(&model)?;
            let mut names = tensors;
            for node in model.nodes()? {
                if operators.contains(&node.operator) {
                    names.extend(node.outputs.into_iter().filter(|name| !name.is_empty()));
                }
            }
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            model.exposing(&names)?.save(&output)?;
        }
        Command::Float16 {
            model,
            output,
            single_precision,
            half_precision,
        } => {
            let single_precision: Vec<&str> = single_precision.iter().map(String::as_str).collect();
            let half_precision: Vec<&str> = half_precision.iter().map(String::as_str).collect();
            Model::load(&model)?
                .to_float16_with_boundary(&single_precision, &half_precision)?
                .save(&output)?;
        }
        Command::PatchGrid {
            model,
            output,
            rows,
            columns,
        } => {
            Model::load(&model)?
                .to_patch_grid(PatchGrid { rows, columns })?
                .save(&output)?;
        }
        Command::TransposeGemmWeights { model, output } => {
            let mut model = Model::load(&model)?;
            model.transpose_gemm_weights()?;
            model.save(&output)?;
        }
        Command::FuseWebgpuAttention {
            model,
            output,
            pad_keys,
        } => {
            let mut model = Model::load(&model)?;
            let count = if pad_keys {
                model.fuse_webgpu_attention_with_key_padding()?
            } else {
                model.fuse_webgpu_attention()?
            };
            model.save(&output)?;
            writeln!(stdout, "{count} fused attention blocks")?;
        }
    }
    Ok(())
}
