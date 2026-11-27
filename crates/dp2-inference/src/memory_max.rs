// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, str::FromStr};

const DEFAULT_CHILD_MEMORY_MAX: u64 = 15 * 1024_u64.pow(3);

/// A systemd memory limit for each inference or model-variant child.
///
/// # Examples
///
/// ```
/// use dp2_inference::ChildMemoryMax;
///
/// let limit: ChildMemoryMax = "128MiB".parse()?;
/// assert_eq!(limit.to_string(), "134217728");
/// # Ok::<(), dp2_inference::InvalidChildMemoryMax>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChildMemoryMax(u64);

impl ChildMemoryMax {
    #[cfg(target_os = "linux")]
    pub(crate) const fn systemd_value(self) -> u64 {
        self.0
    }
}

impl Default for ChildMemoryMax {
    fn default() -> Self {
        Self(DEFAULT_CHILD_MEMORY_MAX)
    }
}

impl fmt::Display for ChildMemoryMax {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == u64::MAX {
            return f.write_str("infinity");
        }
        self.0.fmt(f)
    }
}

/// An invalid child memory limit.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("expected a positive size in bytes, a binary unit such as 2G or 2GiB, or infinity")]
pub struct InvalidChildMemoryMax;

impl FromStr for ChildMemoryMax {
    type Err = InvalidChildMemoryMax;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        if input == "infinity" {
            return Ok(Self(u64::MAX));
        }

        let end = input
            .find(|character: char| !character.is_ascii_digit())
            .unwrap_or(input.len());
        let (number, suffix) = input.split_at(end);
        let exponent = match suffix {
            "" | "B" => 0,
            "K" | "KiB" => 1,
            "M" | "MiB" => 2,
            "G" | "GiB" => 3,
            "T" | "TiB" => 4,
            "P" | "PiB" => 5,
            "E" | "EiB" => 6,
            _ => return Err(InvalidChildMemoryMax),
        };
        number
            .parse::<u64>()
            .ok()
            .and_then(|number| number.checked_mul(1024_u64.pow(exponent)))
            .filter(|&bytes| bytes > 0 && bytes < u64::MAX)
            .map(Self)
            .ok_or(InvalidChildMemoryMax)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{ChildMemoryMax, InvalidChildMemoryMax};

    #[rstest]
    #[case::bytes("4096", Ok("4096"))]
    #[case::short_suffix("2G", Ok("2147483648"))]
    #[case::iec_suffix("32MiB", Ok("33554432"))]
    #[case::unlimited("infinity", Ok("infinity"))]
    #[case::zero("0", Err(InvalidChildMemoryMax))]
    #[case::ambiguous_suffix("1MB", Err(InvalidChildMemoryMax))]
    #[case::overflow("16E", Err(InvalidChildMemoryMax))]
    #[case::reserved("18446744073709551615", Err(InvalidChildMemoryMax))]
    fn parses_scope_limits(
        #[case] input: &str,
        #[case] expected: Result<&str, InvalidChildMemoryMax>,
    ) {
        assert_eq!(
            input
                .parse::<ChildMemoryMax>()
                .map(|limit| limit.to_string()),
            expected.map(str::to_owned)
        );
    }
}
