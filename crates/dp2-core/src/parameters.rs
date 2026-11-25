// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use serde::{Deserialize, Serialize};

/// The group in which a user interface lists an effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EffectGroup {
    /// Effects that change what is behind the subject.
    Background,
    /// Effects that restyle the whole scene.
    Scene,
    /// Effects that show the depth map itself.
    DepthView,
}

/// A value that a user can pick for an effect parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Choice {
    /// The value that the effect receives.
    pub value: String,
    /// The label that a user interface shows.
    pub label: String,
}

/// The values that a user interface offers for an effect parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParameterKind {
    /// The user picks one of these values.
    Choice(Vec<Choice>),
    /// The user turns the parameter on or off. Its values are `true` and
    /// `false`.
    Toggle,
}

/// One parameter that an effect accepts. Effects reject parameters that
/// their descriptor does not list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterSpec {
    /// The key under which the effect receives the value.
    pub key: String,
    /// The label that a user interface shows.
    pub label: String,
    /// The value that the effect uses when the parameter is not set.
    pub default: String,
    /// The values that a user interface offers.
    pub kind: ParameterKind,
}

impl ParameterSpec {
    /// Describes a parameter with a fixed set of values. `choices` lists each
    /// value with its label.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{Choice, ParameterKind, ParameterSpec};
    ///
    /// let spec = ParameterSpec::choice("density", "Density", "light", &[("light", "Light")]);
    /// assert_eq!(
    ///     spec,
    ///     ParameterSpec {
    ///         key: "density".into(),
    ///         label: "Density".into(),
    ///         default: "light".into(),
    ///         kind: ParameterKind::Choice(vec![Choice {
    ///             value: "light".into(),
    ///             label: "Light".into(),
    ///         }]),
    ///     }
    /// );
    /// ```
    #[must_use]
    pub fn choice(key: &str, label: &str, default: &str, choices: &[(&str, &str)]) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            default: default.into(),
            kind: ParameterKind::Choice(
                choices
                    .iter()
                    .map(|(value, label)| Choice {
                        value: (*value).into(),
                        label: (*label).into(),
                    })
                    .collect(),
            ),
        }
    }

    /// Describes a parameter that the user turns on or off.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ParameterKind, ParameterSpec};
    ///
    /// let spec = ParameterSpec::toggle("invert", "Inverted Depth", false);
    /// assert_eq!(
    ///     (spec.default.as_str(), spec.kind),
    ///     ("false", ParameterKind::Toggle)
    /// );
    /// ```
    #[must_use]
    pub fn toggle(key: &str, label: &str, default: bool) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            default: default.to_string(),
            kind: ParameterKind::Toggle,
        }
    }

    /// The values that a user interface offers for this parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ParameterSpec;
    ///
    /// assert_eq!(
    ///     ParameterSpec::toggle("invert", "Inverted Depth", false).values(),
    ///     ["true", "false"]
    /// );
    /// ```
    #[must_use]
    pub fn values(&self) -> Vec<&str> {
        match &self.kind {
            ParameterKind::Choice(choices) => {
                choices.iter().map(|choice| choice.value.as_str()).collect()
            }
            ParameterKind::Toggle => vec!["true", "false"],
        }
    }
}
