// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::time::Duration;

/// How long an inference process may take to answer a call before the
/// session treats it as hung. The limit is [`Deadline::MULTIPLE`] times the
/// session's typical inference time, and at least [`Deadline::SHORTEST`].
///
/// The first call's time is ignored, because an execution provider can
/// compile the model during that call. Until the session has a measurement,
/// the limit is [`Deadline::FIRST`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Deadline {
    calls: u32,
    typical: Option<Duration>,
}

impl Deadline {
    /// The limit until the session has measured an inference.
    pub const FIRST: Duration = Duration::from_secs(300);

    /// The shortest limit.
    pub const SHORTEST: Duration = Duration::from_secs(2);

    /// The limit as a multiple of the typical inference time.
    pub const MULTIPLE: u32 = 8;

    /// Records that a call took `elapsed`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_inference::Deadline;
    ///
    /// let mut deadline = Deadline::default();
    /// deadline.record(Duration::from_secs(80));
    /// deadline.record(Duration::from_secs(1));
    /// assert_eq!(deadline.limit(), Duration::from_secs(8));
    /// ```
    pub fn record(&mut self, elapsed: Duration) {
        self.calls = self.calls.saturating_add(1);
        if self.calls == 1 {
            return;
        }
        // Each measurement moves the typical time a quarter of the way
        // towards it, so one slow frame does not set the limit.
        self.typical = Some(self.typical.map_or(elapsed, |typical| {
            (typical.saturating_mul(3).saturating_add(elapsed)) / 4
        }));
    }

    /// The limit for the next call.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_inference::Deadline;
    ///
    /// assert_eq!(Deadline::default().limit(), Deadline::FIRST);
    /// ```
    #[must_use]
    pub fn limit(&self) -> Duration {
        self.typical.map_or(Self::FIRST, |typical| {
            typical.saturating_mul(Self::MULTIPLE).max(Self::SHORTEST)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::Deadline;

    /// The limit after calls that took `elapsed` milliseconds each, in order.
    #[rstest]
    #[case::no_calls(&[], Deadline::FIRST)]
    #[case::only_the_first_call(&[80_000], Deadline::FIRST)]
    #[case::a_fast_model(&[80_000, 200], Deadline::SHORTEST)]
    #[case::a_slow_model(&[80_000, 1_000], Duration::from_secs(8))]
    #[case::an_average_of_later_calls(&[80_000, 1_000, 5_000], Duration::from_secs(16))]
    fn the_limit_follows_the_measured_time(#[case] elapsed: &[u64], #[case] limit: Duration) {
        let mut deadline = Deadline::default();
        for &millis in elapsed {
            deadline.record(Duration::from_millis(millis));
        }

        assert_eq!(deadline.limit(), limit);
    }
}
