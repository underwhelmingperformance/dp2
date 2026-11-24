// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    sync::{Arc, Mutex, MutexGuard},
    task::{Context, Poll, Waker},
};

#[derive(Debug, Default)]
struct NotifierState {
    version: u64,
    wakers: Vec<Waker>,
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
        for waker in wakers {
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
        ChangeSubscription {
            seen: self.lock().version,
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
#[derive(Debug, Clone)]
pub struct ChangeSubscription {
    notifier: ChangeNotifier,
    seen: u64,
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
            if !state.wakers.iter().any(|w| w.will_wake(cx.waker())) {
                state.wakers.push(cx.waker().clone());
            }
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
