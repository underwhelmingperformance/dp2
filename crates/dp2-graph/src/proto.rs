// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The ONNX protobuf messages, generated from `proto/onnx.proto`.

#![expect(
    clippy::doc_markdown,
    clippy::enum_variant_names,
    clippy::trivially_copy_pass_by_ref,
    reason = "prost generates this code, with names from onnx.proto"
)]

include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
