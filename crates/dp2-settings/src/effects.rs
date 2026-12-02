// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use dp2_core::Colormap;
use dp2_varlink::{
    ColormapInfo, DepthMapSettings, EffectGroupInfo, EffectInfo, EffectParameterInfo,
    EffectSettings,
};

/// The id of the depth map, which takes its colour map and inversion in
/// [`EffectSettings::depth_map`] instead of in its parameters.
const DEPTH_MAP: &str = "depth-map";

/// The depth map's settings when a request leaves them out.
const DEFAULT_DEPTH_MAP: DepthMapSettings = DepthMapSettings {
    colormap: ColormapInfo::Turbo,
    range: None,
    invert: false,
};

/// Effects in one group of the effect list, in the daemon's order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EffectGroupView<'a> {
    /// The group, or `None` for effects listed on their own, such as No
    /// Effect.
    pub(crate) group: Option<EffectGroupInfo>,
    /// The effects.
    pub(crate) effects: Vec<&'a EffectInfo>,
}

/// Groups `effects` for the effect list: the background, scene and depth
/// view groups in that order, then the effects without a group.
#[must_use]
pub(crate) fn effect_groups(effects: &[EffectInfo]) -> Vec<EffectGroupView<'_>> {
    [
        Some(EffectGroupInfo::Background),
        Some(EffectGroupInfo::Scene),
        Some(EffectGroupInfo::DepthView),
        None,
    ]
    .into_iter()
    .map(|group| EffectGroupView {
        group,
        effects: effects
            .iter()
            .filter(|effect| effect.group == group)
            .collect(),
    })
    .filter(|view| !view.effects.is_empty())
    .collect()
}

/// The depth map field that `parameter` sets, if `settings` are the depth
/// map's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthMapField {
    Colormap,
    Invert,
}

fn depth_map_field(
    settings: &EffectSettings,
    parameter: &EffectParameterInfo,
) -> Option<DepthMapField> {
    if settings.id != DEPTH_MAP {
        return None;
    }
    match parameter.key.as_str() {
        "colormap" => Some(DepthMapField::Colormap),
        "invert" => Some(DepthMapField::Invert),
        _ => None,
    }
}

/// Returns the value of `parameter` in `settings`, or its default.
#[must_use]
pub(crate) fn parameter_value(
    settings: &EffectSettings,
    parameter: &EffectParameterInfo,
) -> String {
    let Some(field) = depth_map_field(settings, parameter) else {
        return settings
            .parameters
            .as_ref()
            .and_then(|parameters| parameters.get(&parameter.key))
            .cloned()
            .unwrap_or_else(|| parameter.default.clone());
    };
    let depth_map = settings.depth_map.unwrap_or(DEFAULT_DEPTH_MAP);
    match field {
        DepthMapField::Colormap => Colormap::from(depth_map.colormap).to_string(),
        DepthMapField::Invert => depth_map.invert.to_string(),
    }
}

/// Returns a copy of `settings` with `parameter` set to `value`, or `None`
/// if `value` is not a colour map that the depth map knows.
#[must_use]
pub(crate) fn with_parameter(
    settings: &EffectSettings,
    parameter: &EffectParameterInfo,
    value: &str,
) -> Option<EffectSettings> {
    let mut changed = settings.clone();
    let Some(field) = depth_map_field(settings, parameter) else {
        changed
            .parameters
            .get_or_insert_default()
            .insert(parameter.key.clone(), value.to_owned());
        return Some(changed);
    };
    let mut depth_map = settings.depth_map.unwrap_or(DEFAULT_DEPTH_MAP);
    match field {
        DepthMapField::Colormap => depth_map.colormap = value.parse::<Colormap>().ok()?.into(),
        DepthMapField::Invert => depth_map.invert = value == "true",
    }
    changed.depth_map = Some(depth_map);
    Some(changed)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use dp2_varlink::ParameterKindInfo;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::testing::effects;

    fn parameter(key: &str, kind: ParameterKindInfo, default: &str) -> EffectParameterInfo {
        EffectParameterInfo {
            key: key.into(),
            label: key.into(),
            default: default.into(),
            kind,
            choices: Vec::new(),
        }
    }

    #[test]
    fn effects_are_grouped_in_the_list_order() {
        let effects = effects();

        let groups: Vec<(Option<EffectGroupInfo>, Vec<&str>)> = effect_groups(&effects)
            .into_iter()
            .map(|view| {
                (
                    view.group,
                    view.effects
                        .iter()
                        .map(|effect| effect.id.as_str())
                        .collect(),
                )
            })
            .collect();

        assert_eq!(
            groups,
            vec![
                (Some(EffectGroupInfo::Background), vec!["background-blur"]),
                (Some(EffectGroupInfo::DepthView), vec!["depth-map"]),
                (None, vec!["passthrough"]),
            ]
        );
    }

    #[rstest]
    #[case::colour_map(
        "colormap",
        ParameterKindInfo::Choice,
        "magma",
        ColormapInfo::Magma,
        false
    )]
    #[case::inversion("invert", ParameterKindInfo::Toggle, "true", ColormapInfo::Turbo, true)]
    fn depth_map_parameters_change_its_settings(
        #[case] key: &str,
        #[case] kind: ParameterKindInfo,
        #[case] value: &str,
        #[case] colormap: ColormapInfo,
        #[case] invert: bool,
    ) {
        let settings = EffectSettings {
            id: DEPTH_MAP.into(),
            depth_map: None,
            parameters: None,
        };
        let parameter = parameter(key, kind, "");

        let changed = with_parameter(&settings, &parameter, value);

        assert_eq!(
            changed
                .as_ref()
                .map(|changed| (changed.clone(), parameter_value(changed, &parameter))),
            Some((
                EffectSettings {
                    id: DEPTH_MAP.into(),
                    depth_map: Some(DepthMapSettings {
                        colormap,
                        range: None,
                        invert,
                    }),
                    parameters: None,
                },
                value.to_owned()
            ))
        );
    }

    #[rstest]
    #[case::not_set(None, "medium")]
    #[case::set(Some(BTreeMap::from([("strength".to_owned(), "strong".to_owned())])), "strong")]
    fn a_parameter_without_a_value_has_its_default(
        #[case] parameters: Option<BTreeMap<String, String>>,
        #[case] expected: &str,
    ) {
        let settings = EffectSettings {
            id: "background-blur".into(),
            depth_map: None,
            parameters,
        };

        let value = parameter_value(
            &settings,
            &parameter("strength", ParameterKindInfo::Choice, "medium"),
        );

        assert_eq!(value, expected);
    }

    #[test]
    fn other_parameters_go_in_the_parameter_map() {
        let settings = EffectSettings {
            id: "background-blur".into(),
            depth_map: None,
            parameters: Some(BTreeMap::from([("cutoff".to_owned(), "auto".to_owned())])),
        };

        let changed = with_parameter(
            &settings,
            &parameter("strength", ParameterKindInfo::Choice, "medium"),
            "strong",
        );

        assert_eq!(
            changed,
            Some(EffectSettings {
                parameters: Some(BTreeMap::from([
                    ("cutoff".to_owned(), "auto".to_owned()),
                    ("strength".to_owned(), "strong".to_owned()),
                ])),
                ..settings
            })
        );
    }
}
