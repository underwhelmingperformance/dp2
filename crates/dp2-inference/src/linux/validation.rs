// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::Path;

use dp2_depth::{DepthPro2Config, ExecutionProviderPreference, VariantCheck};
use ndarray::ArrayView4;

use super::{InferenceError, RemoteSession};

/// Checks the variant at `variant` before the backend in `config` uses it, as
/// `docs/model-variants.md` describes. The model that `config` describes runs
/// on the CPU, and the variant runs with `config`'s execution provider, each
/// in a `dp2 infer` child started from `executable` over the same `frames`,
/// preprocessed 1x3xHxW tensors at the model's input size.
///
/// # Errors
///
/// Returns an error when either child cannot load its model or run it.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use dp2_depth::{DepthPro2Config, ExecutionProviderPreference};
/// use dp2_inference::validate_variant;
/// use ndarray::Array4;
///
/// let config = DepthPro2Config {
///     execution_provider: ExecutionProviderPreference::Migraphx,
///     ..DepthPro2Config::new("model.onnx")
/// };
/// let frame = Array4::<f32>::zeros((1, 3, 480, 640));
/// let check = validate_variant(
///     Path::new("/proc/self/exe"),
///     &config,
///     Path::new("model-fp16.onnx"),
///     &[frame.view()],
///     Some(500.0),
/// )?;
/// println!("{check:?}");
/// # Ok::<(), dp2_inference::InferenceError>(())
/// ```
pub fn validate_variant(
    executable: &Path,
    config: &DepthPro2Config,
    variant: &Path,
    frames: &[ArrayView4<'_, f32>],
    focal_length_px: Option<f32>,
) -> Result<VariantCheck, InferenceError> {
    let reference = DepthPro2Config {
        execution_provider: ExecutionProviderPreference::Cpu,
        ..config.clone()
    };
    let candidate = DepthPro2Config {
        model_path: variant.to_owned(),
        ..config.clone()
    };
    let expected = depths(executable, &reference, frames, focal_length_px)?;
    let actual = depths(executable, &candidate, frames, focal_length_px)?;
    Ok(VariantCheck::compare(&expected, &actual))
}

/// The depth of every frame, one after another, from a `dp2 infer` child
/// that runs the model that `config` describes. A streaming model passes its
/// state from each frame to the next.
fn depths(
    executable: &Path,
    config: &DepthPro2Config,
    frames: &[ArrayView4<'_, f32>],
    focal_length_px: Option<f32>,
) -> Result<Vec<f32>, InferenceError> {
    let mut session = RemoteSession::start(executable, config)?;
    let mut all = Vec::new();
    for frame in frames {
        all.extend(session.try_infer(frame, focal_length_px)?.values_meters);
    }
    Ok(all)
}
