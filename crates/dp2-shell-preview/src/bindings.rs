// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    non_camel_case_types,
    reason = "bindgen preserves the names and types from the C headers"
)]

include!(concat!(env!("OUT_DIR"), "/cogl.rs"));
