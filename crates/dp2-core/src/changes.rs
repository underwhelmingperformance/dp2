// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard},
    task::{Context, Poll, Waker},
};

#[derive(Debug, Default)]
struct NotifierState {
    version: u64,
    next_subscription: u64,
    wakers: BTreeMap<u64, Waker>,
}

/// Wakes subscribers when some shared state changes. A subscriber reads the
/// state itself after waking, so several changes between two reads arrive as
/// one wake-up.
#[derive(Debug, Default, Clone)]
pub struct ChangeNotifier {
    state: Arc<Mutex<NotifierState>>,
}

impl ChangeNotifier {
    /// Creates a notifier with no subscribers.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ChangeNotifier;
    ///
    /// let notifier = ChangeNotifier::new();
    /// notifier.notify();
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a change and wakes every waiting subscriber.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ChangeNotifier;
    ///
    /// # futures_executor::block_on(async {
    /// let notifier = ChangeNotifier::new();
    /// let mut changes = notifier.subscribe();
    /// notifier.notify();
    /// changes.changed().await;
    /// # });
    /// ```
    pub fn notify(&self) {
        let wakers = {
            let mut state = self.lock();
            state.version += 1;
            std::mem::take(&mut state.wakers)
        };
        for waker in wakers.into_values() {
            waker.wake();
        }
    }

    /// Returns a subscription to the changes after this call.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ChangeNotifier;
    ///
    /// let notifier = ChangeNotifier::new();
    /// let _changes = notifier.subscribe();
    /// ```
    #[must_use]
    pub fn subscribe(&self) -> ChangeSubscription {
        let version = self.lock().version;
        self.subscription_at(version)
    }

    fn subscription_at(&self, seen: u64) -> ChangeSubscription {
        let mut state = self.lock();
        let id = state.next_subscription;
        state.next_subscription += 1;
        ChangeSubscription {
            id,
            seen,
            notifier: self.clone(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, NotifierState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Waits for the changes that a [`ChangeNotifier`] records.
#[derive(Debug)]
pub struct ChangeSubscription {
    notifier: ChangeNotifier,
    seen: u64,
    id: u64,
}

impl Clone for ChangeSubscription {
    fn clone(&self) -> Self {
        self.notifier.subscription_at(self.seen)
    }
}

impl Drop for ChangeSubscription {
    fn drop(&mut self) {
        self.notifier.lock().wakers.remove(&self.id);
    }
}

impl ChangeSubscription {
    /// Waits until the state has changed since the subscription was created
    /// or since the previous call returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::ChangeNotifier;
    ///
    /// # futures_executor::block_on(async {
    /// let notifier = ChangeNotifier::new();
    /// let mut changes = notifier.subscribe();
    /// notifier.notify();
    /// notifier.notify();
    /// changes.changed().await;
    /// # });
    /// ```
    pub async fn changed(&mut self) {
        std::future::poll_fn(|cx| self.poll_changed(cx)).await;
    }

    fn poll_changed(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        let mut state = self.notifier.lock();
        if state.version == self.seen {
            state
                .wakers
                .entry(self.id)
                .and_modify(|waker| waker.clone_from(cx.waker()))
                .or_insert_with(|| cx.waker().clone());
            return Poll::Pending;
        }
        self.seen = state.version;
        Poll::Ready(())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn dropping_a_quiet_subscription_releases_its_registered_waker() {
        let notifier = ChangeNotifier::new();
        let mut abandoned = notifier.subscribe();
        let mut remaining = abandoned.clone();
        let mut cx = Context::from_waker(Waker::noop());

        assert_eq!(
            (
                abandoned.poll_changed(&mut cx),
                remaining.poll_changed(&mut cx)
            ),
            (Poll::Pending, Poll::Pending)
        );
        drop(abandoned);
        let waiting_with_one_subscription = notifier.lock().wakers.len();
        drop(remaining);

        assert_eq!(
            (waiting_with_one_subscription, notifier.lock().wakers.len()),
            (1, 0)
        );
    }

    #[test]
    fn coalesces_changes_between_reads_and_waits_for_the_next() {
        let notifier = ChangeNotifier::new();
        let mut changes = notifier.subscribe();
        let mut cx = Context::from_waker(Waker::noop());

        let before = changes.poll_changed(&mut cx);
        notifier.notify();
        notifier.notify();
        let first = changes.poll_changed(&mut cx);
        let second = changes.poll_changed(&mut cx);

        assert_eq!(
            (before, first, second),
            (Poll::Pending, Poll::Ready(()), Poll::Pending)
        );
    }
}
