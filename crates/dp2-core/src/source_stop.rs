// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard},
};

use tokio_util::sync::CancellationToken;

type Wake = Box<dyn Fn() + Send>;

/// Tells an opened [`crate::VideoSource`] to stop, and wakes it when that
/// happens.
///
/// The pipeline requests the stop when the source is replaced, when the
/// camera stops, or on shutdown. A source that waits for frames registers a
/// callback with [`SourceStop::on_request`] so the request wakes it at once.
/// Clones share the same signal.
#[derive(Clone, Default)]
pub struct SourceStop {
    inner: Arc<StopInner>,
}

#[derive(Default)]
struct StopInner {
    requested: CancellationToken,
    wakes: Mutex<WakeList>,
}

#[derive(Default)]
struct WakeList {
    next: u64,
    callbacks: BTreeMap<u64, Wake>,
}

/// A stop callback which is removed when this registration is dropped.
#[must_use = "the registration keeps the callback active"]
pub struct StopRegistration {
    stop: SourceStop,
    id: Option<u64>,
}

impl Drop for StopRegistration {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.stop.wakes().callbacks.remove(&id);
        }
    }
}

impl std::fmt::Debug for SourceStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceStop")
            .field("requested", &self.is_requested())
            .finish_non_exhaustive()
    }
}

impl SourceStop {
    /// Creates a signal that has not been requested.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceStop;
    ///
    /// assert!(!SourceStop::new().is_requested());
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn wakes(&self) -> MutexGuard<'_, WakeList> {
        self.inner
            .wakes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether the stop has been requested.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceStop;
    ///
    /// let stop = SourceStop::new();
    /// stop.request();
    /// assert!(stop.is_requested());
    /// ```
    #[must_use]
    pub fn is_requested(&self) -> bool {
        self.inner.requested.is_cancelled()
    }

    /// Waits until a stop is requested.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceStop;
    ///
    /// let stop = SourceStop::new();
    /// stop.request();
    /// futures_executor::block_on(stop.requested());
    /// ```
    pub async fn requested(&self) {
        self.inner.requested.cancelled().await;
    }

    /// Requests the stop and runs every registered callback once. Later
    /// requests change nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::{
    ///     Arc,
    ///     atomic::{AtomicUsize, Ordering},
    /// };
    ///
    /// use dp2_core::SourceStop;
    ///
    /// let stop = SourceStop::new();
    /// let woken = Arc::new(AtomicUsize::new(0));
    /// let counter = Arc::clone(&woken);
    /// stop.on_request(move || {
    ///     counter.fetch_add(1, Ordering::AcqRel);
    /// });
    /// stop.request();
    /// stop.request();
    /// assert_eq!(woken.load(Ordering::Acquire), 1);
    /// ```
    pub fn request(&self) {
        // Taking the callbacks under the lock that `on_request` uses means a
        // callback registered at the same time either runs here or sees the
        // flag and runs itself.
        let wakes = {
            let mut wakes = self.wakes();
            if self.is_requested() {
                return;
            }
            self.inner.requested.cancel();
            std::mem::take(&mut wakes.callbacks)
        };
        for wake in wakes.into_values() {
            wake();
        }
    }

    /// Registers `wake` to run when the stop is requested. If it has already
    /// been requested, `wake` runs at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::{
    ///     Arc,
    ///     atomic::{AtomicBool, Ordering},
    /// };
    ///
    /// use dp2_core::SourceStop;
    ///
    /// let stop = SourceStop::new();
    /// stop.request();
    /// let woken = Arc::new(AtomicBool::new(false));
    /// let flag = Arc::clone(&woken);
    /// stop.on_request(move || flag.store(true, Ordering::Release));
    /// assert!(woken.load(Ordering::Acquire));
    /// ```
    pub fn on_request(&self, wake: impl Fn() + Send + 'static) {
        self.add_callback(Box::new(wake));
    }

    /// Runs `wake` on a stop request while the registration exists. If the
    /// request has already arrived, runs `wake` immediately. Dropping the
    /// registration can race with a request that has already begun.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::SourceStop;
    ///
    /// let stop = SourceStop::new();
    /// let registration = stop.register(|| panic!("callback was removed"));
    /// drop(registration);
    /// stop.request();
    /// ```
    pub fn register(&self, wake: impl Fn() + Send + 'static) -> StopRegistration {
        StopRegistration {
            stop: self.clone(),
            id: self.add_callback(Box::new(wake)),
        }
    }

    fn add_callback(&self, wake: Wake) -> Option<u64> {
        {
            let mut wakes = self.wakes();
            if !self.is_requested() {
                let id = wakes.next;
                wakes.next += 1;
                wakes.callbacks.insert(id, wake);
                return Some(id);
            }
        }
        wake();
        None
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, thread};

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn a_request_from_another_thread_wakes_a_waiting_source() {
        let stop = SourceStop::new();
        let (woken_tx, woken_rx) = mpsc::channel();
        stop.on_request(move || {
            let _ = woken_tx.send(());
        });

        let requester = stop.clone();
        let handle = thread::spawn(move || requester.request());
        let woken = woken_rx.recv();
        handle.join().expect("requesting thread panicked");

        assert_eq!((woken, stop.is_requested()), (Ok(()), true));
    }
}
