// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{fmt, str::FromStr, time::Duration};

use serde::{Deserialize, Serialize};

/// How long the daemon keeps something that is not in use before it releases
/// it: the camera's input before standby, or the loaded depth model.
///
/// In text and in saved settings, a delay is a number of seconds or `never`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "Saved", into = "Saved")]
pub enum IdleDelay {
    /// The daemon never releases it.
    Never,
    /// The daemon releases it after this long.
    After(Duration),
}

impl IdleDelay {
    /// The delay, or `None` for [`IdleDelay::Never`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_core::IdleDelay;
    ///
    /// assert_eq!(
    ///     [
    ///         IdleDelay::After(Duration::from_secs(10)).delay(),
    ///         IdleDelay::Never.delay()
    ///     ],
    ///     [Some(Duration::from_secs(10)), None]
    /// );
    /// ```
    #[must_use]
    pub const fn delay(self) -> Option<Duration> {
        match self {
            Self::Never => None,
            Self::After(delay) => Some(delay),
        }
    }

    /// The delay of a number of seconds, or [`IdleDelay::Never`] for `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_core::IdleDelay;
    ///
    /// assert_eq!(
    ///     [
    ///         IdleDelay::from_seconds(Some(10)),
    ///         IdleDelay::from_seconds(None)
    ///     ],
    ///     [IdleDelay::After(Duration::from_secs(10)), IdleDelay::Never]
    /// );
    /// ```
    #[must_use]
    pub const fn from_seconds(seconds: Option<u64>) -> Self {
        match seconds {
            Some(seconds) => Self::After(Duration::from_secs(seconds)),
            None => Self::Never,
        }
    }

    /// The delay in whole seconds, or `None` for [`IdleDelay::Never`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::IdleDelay;
    ///
    /// assert_eq!(IdleDelay::from_seconds(Some(300)).seconds(), Some(300));
    /// ```
    #[must_use]
    pub const fn seconds(self) -> Option<u64> {
        match self {
            Self::Never => None,
            Self::After(delay) => Some(delay.as_secs()),
        }
    }
}

impl fmt::Display for IdleDelay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.seconds() {
            Some(seconds) => write!(f, "{seconds}"),
            None => f.write_str("never"),
        }
    }
}

/// Why an idle delay is neither a number of seconds nor `never`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("expected a number of seconds or 'never', got '{0}'")]
pub struct IdleDelayError(String);

/// Parses a number of seconds or `never`.
///
/// # Errors
///
/// Returns an [`IdleDelayError`] for any other value.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
///
/// use dp2_core::IdleDelay;
///
/// assert_eq!(
///     ["30".parse::<IdleDelay>()?, "never".parse()?],
///     [IdleDelay::After(Duration::from_secs(30)), IdleDelay::Never]
/// );
/// assert_eq!(
///     "soon".parse::<IdleDelay>().map_err(|err| err.to_string()),
///     Err("expected a number of seconds or 'never', got 'soon'".to_owned())
/// );
/// # Ok::<(), dp2_core::IdleDelayError>(())
/// ```
impl FromStr for IdleDelay {
    type Err = IdleDelayError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw == "never" {
            return Ok(Self::Never);
        }
        raw.parse()
            .map(|seconds| Self::from_seconds(Some(seconds)))
            .map_err(|_| IdleDelayError(raw.into()))
    }
}

/// An [`IdleDelay`] in a settings file: a number of seconds, or `"never"`.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Saved {
    Seconds(u64),
    Never(Never),
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Never {
    Never,
}

impl From<Saved> for IdleDelay {
    fn from(saved: Saved) -> Self {
        match saved {
            Saved::Seconds(seconds) => Self::from_seconds(Some(seconds)),
            Saved::Never(Never::Never) => Self::Never,
        }
    }
}

impl From<IdleDelay> for Saved {
    fn from(delay: IdleDelay) -> Self {
        delay
            .seconds()
            .map_or(Self::Never(Never::Never), Self::Seconds)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::seconds(IdleDelay::from_seconds(Some(300)), "300")]
    #[case::never(IdleDelay::Never, "\"never\"")]
    fn a_delay_is_saved_as_seconds_or_never(
        #[case] delay: IdleDelay,
        #[case] saved: &str,
    ) -> Result<(), serde_json::Error> {
        assert_eq!(
            (
                serde_json::to_string(&delay)?,
                serde_json::from_str::<IdleDelay>(saved)?,
                delay.to_string().parse::<IdleDelay>(),
            ),
            (saved.to_owned(), delay, Ok(delay))
        );
        Ok(())
    }
}
