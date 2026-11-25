// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! A stand-in for the Hugging Face Hub that serves local model files, for
//! testing `dp2` downloads without the network.

mod hub;

pub use hub::{
    COMMIT, HostedFile, HostedFileArg, HubMode, InvalidHostedFile, TestHub, UnknownMode,
};
