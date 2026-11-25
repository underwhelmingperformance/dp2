// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{
    Condvar, Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use crate::VideoSource;

/// Everything that decides which source the pipeline reads, behind one lock.
#[derive(Default)]
struct SourceState {
    /// The source chosen last, which `start` opens again.
    selected: Option<String>,
    /// An opened source that the pipeline loop has not yet taken.
    pending: Option<Box<dyn VideoSource>>,
    /// Whether the pipeline is receiving frames from a source.
    live: bool,
    stopped: bool,
    stay_alive: bool,
}

/// What the pipeline loop does next with its source.
pub(crate) enum SourceStep {
    /// Keep reading the current source.
    Read,
    /// Replace the current source with a newly opened one of this
    /// generation.
    Switch(Box<dyn VideoSource>, u64),
    /// Drop the current source, because the camera is stopped.
    Release,
    /// Shutdown was requested.
    Shutdown,
}

/// The pipeline's source state and the condition variable that the pipeline
/// loop waits on.
///
/// `generation` and `shutdown` are atomics because a source's stop predicate
/// reads them every few milliseconds, but they change only while the state
/// lock is held, so a waiter that checks them under the lock cannot miss a
/// change.
#[derive(Default)]
pub(crate) struct SourceSlot {
    state: Mutex<SourceState>,
    changed: Condvar,
    generation: AtomicU64,
    shutdown: AtomicBool,
}

/// Whether the camera is stopped and whether the pipeline receives frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Phase {
    pub(crate) stopped: bool,
    pub(crate) live: bool,
}

impl SourceSlot {
    fn lock(&self) -> MutexGuard<'_, SourceState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn wait<'a>(&self, guard: MutexGuard<'a, SourceState>) -> MutexGuard<'a, SourceState> {
        self.changed
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(crate) fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub(crate) fn request_shutdown(&self) {
        let _state = self.lock();
        self.shutdown.store(true, Ordering::Release);
        self.changed.notify_all();
    }

    pub(crate) fn phase(&self) -> Phase {
        let state = self.lock();
        Phase {
            stopped: state.stopped,
            live: state.live,
        }
    }

    pub(crate) fn set_stay_alive(&self, stay_alive: bool) {
        self.lock().stay_alive = stay_alive;
    }

    pub(crate) fn stays_alive(&self) -> bool {
        self.lock().stay_alive
    }

    pub(crate) fn selected(&self) -> Option<String> {
        self.lock().selected.clone()
    }

    /// Whether `name` is the source being read or about to be read.
    pub(crate) fn is_reading(&self, name: &str) -> bool {
        let state = self.lock();
        state.selected.as_deref() == Some(name) && (state.pending.is_some() || state.live)
    }

    /// Records `name` as the source to open when the camera starts.
    pub(crate) fn select(&self, name: String) {
        self.lock().selected = Some(name);
    }

    /// Returns the generation that a source opened now will have once it is
    /// queued. Its stop predicate compares against this value.
    pub(crate) fn next_generation(&self) -> u64 {
        self.generation() + 1
    }

    /// Queues an opened source of `generation` and records `name` as
    /// selected. The current source sees its generation change and ends, and
    /// the pipeline switches to the queued one. Returns a source that was
    /// queued earlier and not taken, for the caller to drop outside the lock.
    pub(crate) fn queue(
        &self,
        source: Box<dyn VideoSource>,
        generation: u64,
        name: String,
    ) -> Option<Box<dyn VideoSource>> {
        let mut state = self.lock();
        let replaced = state.pending.replace(source);
        state.selected = Some(name);
        self.generation.store(generation, Ordering::Release);
        self.changed.notify_all();
        replaced
    }

    /// Marks the camera stopped and makes the current source end. Returns
    /// whether the camera was running, and a queued source to drop outside
    /// the lock.
    pub(crate) fn stop(&self) -> (bool, Option<Box<dyn VideoSource>>) {
        let mut state = self.lock();
        if state.stopped {
            return (false, None);
        }
        state.stopped = true;
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.changed.notify_all();
        (true, state.pending.take())
    }

    /// Marks the camera running. `opened` is a source that the caller opened
    /// while the camera was stopped, and it is queued. Returns whether the
    /// camera was stopped.
    pub(crate) fn start(&self, opened: Option<(Box<dyn VideoSource>, u64, String)>) -> bool {
        let mut state = self.lock();
        if !state.stopped {
            return false;
        }
        state.stopped = false;
        if let Some((source, generation, name)) = opened {
            state.pending = Some(source);
            state.selected = Some(name);
            self.generation.store(generation, Ordering::Release);
        }
        self.changed.notify_all();
        true
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.lock().stopped
    }

    /// Decides what the pipeline loop does next. Blocks while the camera is
    /// stopped and no source is held, and while there is no source at all.
    pub(crate) fn next_step(&self, has_current: bool) -> SourceStep {
        let mut state = self.lock();
        loop {
            if self.is_shutdown() {
                return SourceStep::Shutdown;
            }
            if state.stopped {
                if has_current {
                    return SourceStep::Release;
                }
                state = self.wait(state);
                continue;
            }
            if let Some(source) = state.pending.take() {
                return SourceStep::Switch(source, self.generation());
            }
            if has_current {
                return SourceStep::Read;
            }
            state = self.wait(state);
        }
    }

    /// Records that the pipeline receives frames. Returns whether that is new.
    pub(crate) fn set_live(&self) -> bool {
        let mut state = self.lock();
        !std::mem::replace(&mut state.live, true)
    }

    /// Records that the pipeline dropped its source because the camera is
    /// stopped.
    pub(crate) fn released(&self) {
        self.lock().live = false;
    }

    /// Records that the source of `generation` ended and returns whether the
    /// pipeline waits for another source. It waits when the camera is
    /// stopped, when a replacement is queued, when the source ended because a
    /// newer generation replaced it, or when the pipeline stays alive when
    /// idle. Otherwise the pipeline ends.
    pub(crate) fn ended(&self, generation: u64) -> bool {
        let mut state = self.lock();
        state.live = false;
        state.stopped
            || state.pending.is_some()
            || self.generation() != generation
            || state.stay_alive
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::testing::FakeVideoSource;

    fn source() -> Box<dyn VideoSource> {
        Box::new(FakeVideoSource::empty("cam0", "Camera"))
    }

    #[rstest]
    #[case::nothing_explains_it(false, false, false, false, false)]
    #[case::replaced_by_a_newer_generation(true, false, false, false, true)]
    #[case::replacement_queued(false, true, false, false, true)]
    #[case::camera_stopped(false, false, true, false, true)]
    #[case::stays_alive_when_idle(false, false, false, true, true)]
    fn an_ended_source_makes_the_pipeline_wait_only_for_a_reason(
        #[case] newer_generation: bool,
        #[case] queued: bool,
        #[case] stopped: bool,
        #[case] stay_alive: bool,
        #[case] waits: bool,
    ) {
        let slot = SourceSlot::default();
        slot.set_stay_alive(stay_alive);
        if newer_generation || queued {
            drop(slot.queue(source(), 1, "cam0".into()));
        }
        if newer_generation {
            let SourceStep::Switch(..) = slot.next_step(false) else {
                panic!("expected the queued source");
            };
        }
        if stopped {
            drop(slot.stop());
        }

        assert_eq!(slot.ended(0), waits);
    }

    #[test]
    fn a_shutdown_request_wakes_a_waiting_pipeline() {
        let slot = Arc::new(SourceSlot::default());
        let waiter = Arc::clone(&slot);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let step = waiter.next_step(false);
            let _ = done_tx.send(matches!(step, SourceStep::Shutdown));
        });

        std::thread::sleep(Duration::from_millis(20));
        slot.request_shutdown();
        let woke = done_rx.recv_timeout(Duration::from_secs(5));
        worker.join().expect("waiting thread panicked");

        assert_eq!(woke, Ok(true));
    }

    #[test]
    fn a_pipeline_holding_a_source_releases_it_after_stop() {
        let slot = SourceSlot::default();
        let before = matches!(slot.next_step(true), SourceStep::Read);
        drop(slot.stop());
        let after = matches!(slot.next_step(true), SourceStep::Release);

        assert_eq!((before, after), (true, true));
    }
}
