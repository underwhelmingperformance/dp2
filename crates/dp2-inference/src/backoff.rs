// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::time::Duration;

/// When to start an inference process again after it fails. The delay
/// doubles with each failure in a row, from [`Backoff::FIRST`] up to
/// [`Backoff::LONGEST`], and a success resets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Backoff {
    failures: u32,
    retry_at: Duration,
}

impl Backoff {
    /// The delay after the first failure.
    pub const FIRST: Duration = Duration::from_millis(500);

    /// The longest delay.
    pub const LONGEST: Duration = Duration::from_secs(30);

    /// Records a failure at `now`, the time on the supervisor's clock.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_inference::Backoff;
    ///
    /// let mut backoff = Backoff::default();
    /// backoff.failed(Duration::from_secs(10));
    /// assert!(!backoff.may_retry(Duration::from_secs(10)));
    /// ```
    pub fn failed(&mut self, now: Duration) {
        self.failures = self.failures.saturating_add(1);
        let doublings = self.failures.saturating_sub(1).min(16);
        let delay = Self::FIRST
            .saturating_mul(1 << doublings)
            .min(Self::LONGEST);
        self.retry_at = now.saturating_add(delay);
    }

    /// Records a success, after which the next failure waits only
    /// [`Backoff::FIRST`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_inference::Backoff;
    ///
    /// let mut backoff = Backoff::default();
    /// backoff.failed(Duration::ZERO);
    /// backoff.succeeded();
    /// assert_eq!(backoff, Backoff::default());
    /// ```
    pub const fn succeeded(&mut self) {
        self.failures = 0;
        self.retry_at = Duration::ZERO;
    }

    /// The number of failures in a row.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_inference::Backoff;
    ///
    /// let mut backoff = Backoff::default();
    /// backoff.failed(Duration::ZERO);
    /// backoff.failed(Duration::ZERO);
    /// assert_eq!(backoff.failures(), 2);
    /// ```
    #[must_use]
    pub const fn failures(&self) -> u32 {
        self.failures
    }

    /// Whether a new attempt may start at `now`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dp2_inference::Backoff;
    ///
    /// assert!(Backoff::default().may_retry(Duration::ZERO));
    /// ```
    #[must_use]
    pub const fn may_retry(&self, now: Duration) -> bool {
        now.as_nanos() >= self.retry_at.as_nanos()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::Backoff;

    /// Whether a retry may start just before and exactly when the delay
    /// after `failures` failures in a row, at time zero, has passed.
    #[rstest]
    #[case::one_failure(1, Duration::from_millis(500))]
    #[case::two_failures(2, Duration::from_secs(1))]
    #[case::four_failures(4, Duration::from_secs(4))]
    #[case::many_failures(12, Duration::from_secs(30))]
    fn the_delay_doubles_up_to_a_limit(#[case] failures: u32, #[case] delay: Duration) {
        let mut backoff = Backoff::default();
        for _ in 0..failures {
            backoff.failed(Duration::ZERO);
        }

        let windows = (
            backoff.may_retry(delay.saturating_sub(Duration::from_millis(1))),
            backoff.may_retry(delay),
        );

        assert_eq!(windows, (false, true));
    }

    #[test]
    fn a_success_resets_the_delay() {
        let mut backoff = Backoff::default();
        for _ in 0..5 {
            backoff.failed(Duration::ZERO);
        }
        backoff.succeeded();
        backoff.failed(Duration::from_secs(100));

        assert_eq!(
            backoff.may_retry(Duration::from_secs(100) + Backoff::FIRST),
            true
        );
    }
}
