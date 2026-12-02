// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Compiles the WGSL compute shaders in `shaders/` to SPIR-V in `OUT_DIR`.

use std::{env, fs, io, path::PathBuf};

use naga::{
    back::spv,
    front::wgsl,
    proc::{BoundsCheckPolicies, BoundsCheckPolicy},
    valid::{Capabilities, ValidationFlags, Validator},
};

/// Each shader and the files that make it up, in order. WGSL has no
/// `include`, so shared code is a file that goes in front.
const SHADERS: &[(&str, &[&str])] = &[
    ("anaglyph", &["effect", "palette", "anaglyph"]),
    ("background_blur", &["effect", "background_blur"]),
    ("background_replace", &["effect", "background_replace"]),
    ("box_blur_horizontal", &["box_blur", "box_blur_horizontal"]),
    ("box_blur_vertical", &["box_blur", "box_blur_vertical"]),
    ("colour_pop", &["effect", "colour_pop"]),
    ("convert", &["convert"]),
    ("depth_bounds", &["depth_bounds"]),
    ("depth_colour", &["palette", "depth_colour"]),
    ("depth_contours", &["effect", "palette", "depth_contours"]),
    ("depth_fog", &["effect", "depth_fog"]),
    ("depth_of_field", &["effect", "depth_of_field"]),
    ("depth_relight", &["effect", "palette", "depth_relight"]),
    ("depth_resample", &["depth_samples", "depth_resample"]),
    ("motion_halve", &["motion_halve"]),
    ("motion_match", &["motion_match"]),
    ("motion_median", &["motion_median"]),
    ("motion_reduce", &["motion_reduce"]),
    ("motion_warp", &["depth_samples", "motion_warp"]),
    ("pack_output", &["pack_output"]),
    ("preprocess", &["resample", "preprocess"]),
    ("split_view", &["effect", "palette", "split_view"]),
    ("thumbnail", &["thumbnail"]),
    ("statistics_count", &["statistics", "statistics_count"]),
    ("statistics_setup", &["statistics", "statistics_setup"]),
    (
        "statistics_histogram",
        &["statistics", "statistics_histogram"],
    ),
    ("statistics_select", &["statistics", "statistics_select"]),
    ("statistics_finish", &["statistics", "statistics_finish"]),
    ("preprocess_packed", &["resample", "preprocess_packed"]),
];

/// Why a shader could not be compiled.
#[derive(Debug, thiserror::Error)]
enum BuildError {
    #[error("cargo did not set OUT_DIR")]
    NoOutDir,
    #[error("could not read {path}")]
    Read {
        path: String,
        #[source]
        source: io::Error,
    },
    #[error("{path} is not valid WGSL")]
    Parse {
        path: String,
        #[source]
        source: wgsl::ParseError,
    },
    #[error("{path} failed validation")]
    Validate {
        path: String,
        #[source]
        source: Box<naga::WithSpan<naga::valid::ValidationError>>,
    },
    #[error("{path} could not be written as SPIR-V")]
    Write {
        path: String,
        #[source]
        source: spv::Error,
    },
    #[error("could not write the SPIR-V for {path}")]
    Save {
        path: String,
        #[source]
        source: io::Error,
    },
}

fn main() -> Result<(), BuildError> {
    // Every index stays inside its array or buffer, so a frame whose size or
    // offset comes from another process cannot make a shader read or write
    // outside its buffers. naga cannot skip out-of-range atomic accesses,
    // which the statistics shaders use, so buffer indices are clamped.
    let options = spv::Options {
        bounds_check_policies: BoundsCheckPolicies {
            index: BoundsCheckPolicy::ReadZeroSkipWrite,
            buffer: BoundsCheckPolicy::Restrict,
            image_load: BoundsCheckPolicy::ReadZeroSkipWrite,
            binding_array: BoundsCheckPolicy::Restrict,
        },
        ..spv::Options::default()
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or(BuildError::NoOutDir)?);
    for (name, parts) in SHADERS {
        let mut source = String::new();
        for part in *parts {
            let part_path = format!("shaders/{part}.wgsl");
            println!("cargo::rerun-if-changed={part_path}");
            let text = fs::read_to_string(&part_path).map_err(|source| BuildError::Read {
                path: part_path.clone(),
                source,
            })?;
            source.push_str(&text);
        }
        let path = format!("shaders/{name}.wgsl");
        let module = wgsl::parse_str(&source).map_err(|source| BuildError::Parse {
            path: path.clone(),
            source,
        })?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .map_err(|source| BuildError::Validate {
                path: path.clone(),
                source: Box::new(source),
            })?;
        let words =
            spv::write_vec(&module, &info, &options, None).map_err(|source| BuildError::Write {
                path: path.clone(),
                source,
            })?;
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        fs::write(out.join(format!("{name}.spv")), bytes)
            .map_err(|source| BuildError::Save { path, source })?;
    }
    Ok(())
}
