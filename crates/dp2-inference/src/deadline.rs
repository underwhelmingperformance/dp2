// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::time::Duration;

use dp2_core::ExecutionProvider;

/// How long an inference process may take to answer a call before the
/// session treats it as hung. The limit is [`Deadline::MULTIPLE`] times the
/// session's typical inference time, and at least [`Deadline::SHORTEST`].
///
/// The first successful inference may include model compilation. It does
/// not contribute to the running average. A session on `MIGraphX` has a
/// longer deadline for that first inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadline {
    first: Option<Duration>,
    typical: Option<Duration>,
}

impl Deadline {
    /// The usual limit before the session has a timing sample.
    pub const FIRST: Duration = Duration::from_secs(300);

    /// The shortest limit.
    pub const SHORTEST: Duration = Duration::from_secs(2);

    /// The limit as a multiple of the typical inference time.
    pub const MULTIPLE: u32 = 8;

    /// Starts the deadline for a session on `provider`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ExecutionProvider;
    /// use dp2_inference::Deadline;
    ///
    /// assert_eq!(
    ///     Deadline::for_provider(ExecutionProvider::Cpu).limit(),
    ///     Deadline::FIRST
    /// );
    /// ```
    #[must_use]
    pub fn for_provider(provider: ExecutionProvider) -> Self {
        let first = match provider {
            ExecutionProvider::Migraphx => Duration::from_mins(20),
            _ => Self::FIRST,
        };
        Self {
            first: Some(first),
            typical: None,
        }
    }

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
        if self.first.take().is_some() {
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
        self.typical
            .map_or(self.first.unwrap_or(Self::FIRST), |typical| {
                typical.saturating_mul(Self::MULTIPLE).max(Self::SHORTEST)
            })
    }
}

impl Default for Deadline {
    fn default() -> Self {
        Self::for_provider(ExecutionProvider::Cpu)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use dp2_core::ExecutionProvider;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::Deadline;

    #[rstest]
    #[case::cpu(ExecutionProvider::Cpu, Duration::from_secs(300))]
    #[case::migraphx(ExecutionProvider::Migraphx, Duration::from_secs(1200))]
    fn only_the_first_call_gets_the_provider_limit(
        #[case] provider: ExecutionProvider,
        #[case] first: Duration,
    ) {
        let mut deadline = Deadline::for_provider(provider);
        let before_first = deadline.limit();
        deadline.record(first);
        let after_first = deadline.limit();
        deadline.record(Duration::from_millis(50));

        assert_eq!(
            (before_first, after_first, deadline.limit()),
            (first, Deadline::FIRST, Deadline::SHORTEST)
        );
    }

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
