// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Checks that the shipped translations refer only to strings that exist.

use std::collections::BTreeSet;

use dp2_core::{EffectRegistry, ParameterKind};
use pretty_assertions::assert_eq;

/// Returns the msgids of a PO file, without the header's empty msgid.
fn msgids(po: &str) -> BTreeSet<String> {
    po.lines()
        .filter_map(|line| line.strip_prefix("msgid \""))
        .filter_map(|rest| rest.strip_suffix('"'))
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The labels that the daemon sends: effect names, parameter labels and
/// choice labels.
fn daemon_labels() -> BTreeSet<String> {
    let mut labels = BTreeSet::new();
    for effect in EffectRegistry::with_builtin_effects().descriptors() {
        labels.insert(effect.name);
        for parameter in effect.parameters {
            labels.insert(parameter.label);
            if let ParameterKind::Choice(choices) = parameter.kind {
                labels.extend(choices.into_iter().map(|choice| choice.label));
            }
        }
    }
    labels
}

#[test]
fn every_british_entry_translates_a_string_that_exists() {
    let template = msgids(include_str!("../po/dp2-settings.pot"));
    let daemon = daemon_labels();

    let unknown: Vec<String> = msgids(include_str!("../po/en_GB.po"))
        .into_iter()
        .filter(|id| !template.contains(id) && !daemon.contains(id))
        .collect();

    assert_eq!(unknown, Vec::<String>::new());
}
