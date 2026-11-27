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

fn daemon_strings() -> BTreeSet<String> {
    let mut strings = BTreeSet::new();
    for effect in EffectRegistry::with_builtin_effects().descriptors() {
        strings.extend([effect.name, effect.description]);
        for parameter in effect.parameters {
            strings.insert(parameter.label);
            if let ParameterKind::Choice(choices) = parameter.kind {
                strings.extend(choices.into_iter().map(|choice| choice.label));
            }
        }
    }
    strings
}

#[test]
fn every_british_entry_translates_a_string_that_exists() {
    let template = msgids(include_str!("../po/dp2-settings.pot"));
    let daemon = daemon_strings();

    let unknown: Vec<String> = msgids(include_str!("../po/en_GB.po"))
        .into_iter()
        .filter(|id| !template.contains(id) && !daemon.contains(id))
        .collect();

    assert_eq!(unknown, Vec::<String>::new());
}
