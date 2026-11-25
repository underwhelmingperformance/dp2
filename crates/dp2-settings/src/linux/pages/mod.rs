// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

mod effects;
mod input;
mod models;
mod size_row;

pub(crate) use effects::EffectsPage;
pub(crate) use input::InputPage;
pub(crate) use models::ModelsPage;
use size_row::{model_size_detail, size_row_suffix};
pub(crate) use size_row::{model_size_label, size_label_for};
