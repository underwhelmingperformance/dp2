// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{
    Condvar, Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use crate::{EndOfStream, SourceName, SourceStop, VideoSource};

/// Identifies one opening of a source. Every open reserves a new generation,
/// and an opened source keeps running while its generation is the slot's
/// current generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SourceGeneration(u64);

impl SourceGeneration {
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

/// Whether the pipeline receives frames from its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feed {
    Waiting,
    Live,
}

/// An opened source that the pipeline loop has not taken yet.
struct QueuedSource {
    source: Box<dyn VideoSource>,
    generation: SourceGeneration,
}

/// Whether the camera is on, and what the pipeline loop has to do with its
/// source.
enum Activity {
    /// The camera is on.
    Running {
        feed: Feed,
        queued: Option<QueuedSource>,
    },
    /// The camera is off, and the pipeline loop has not yet released a source
    /// that was delivering frames.
    Stopping,
    /// The camera is off.
    Stopped,
    /// The pipeline loop has ended, and the camera cannot start again.
    Exited,
}

impl Default for Activity {
    fn default() -> Self {
        Self::Running {
            feed: Feed::Waiting,
            queued: None,
        }
    }
}

/// Everything that decides which source the pipeline reads, behind one lock.
#[derive(Default)]
struct SourceState {
    /// The source chosen last, which `start` opens again.
    selected: Option<SourceName>,
    activity: Activity,
    /// The newest generation that `next_generation` has handed out.
    reserved: SourceGeneration,
    /// The stop signals of opened sources, by generation, until each one is
    /// requested.
    stops: Vec<(SourceGeneration, SourceStop)>,
    end_of_stream: EndOfStream,
}

impl SourceState {
    fn next_generation(&mut self) -> SourceGeneration {
        self.reserved = SourceGeneration(self.reserved.0 + 1);
        self.reserved
    }
}

/// What the pipeline loop does next with its source.
pub(crate) enum SourceStep {
    /// Keep reading the current source.
    Read,
    /// Replace the current source with a newly opened one of this
    /// generation.
    Switch(Box<dyn VideoSource>, SourceGeneration),
    /// Drop the current source, because the camera is stopped.
    Release,
    /// Shutdown was requested.
    Shutdown,
}

/// What [`SourceSlot::queue`] did with an opened source. The sources that it
/// hands back are for the caller to drop outside the lock.
pub(crate) enum Queued {
    /// The pipeline switches to the source. `replaced` is a source that was
    /// queued earlier and not taken.
    Accepted {
        replaced: Option<Box<dyn VideoSource>>,
    },
    /// The camera stopped while the source opened. The source is recorded as
    /// selected, so starting the camera opens it again.
    Stopped(Box<dyn VideoSource>),
    /// A source requested later was queued first, so this one is not used.
    Superseded(Box<dyn VideoSource>),
}

/// Whether the camera is on and whether the pipeline receives frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Stopped,
    WaitingForSource,
    Live,
    Exited,
}

/// The pipeline's source state and the condition variable that the pipeline
/// loop waits on.
///
/// `current` and `shutdown` are atomics because a source's stop predicate
/// reads them every few milliseconds, but they change only while the state
/// lock is held, so a waiter that checks them under the lock cannot miss a
/// change.
#[derive(Default)]
pub(crate) struct SourceSlot {
    state: Mutex<SourceState>,
    changed: Condvar,
    current: AtomicU64,
    shutdown: AtomicBool,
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

    /// Returns the generation of the source that should be running.
    pub(crate) fn generation(&self) -> SourceGeneration {
        SourceGeneration(self.current.load(Ordering::Acquire))
    }

    /// Makes `generation` current and requests the stop of every source of
    /// an older generation. Sources of newer generations are still opening and
    /// keep their signals.
    fn advance(&self, state: &mut SourceState, generation: SourceGeneration) {
        self.current.store(generation.0, Ordering::Release);
        state.stops.retain(|(opened, stop)| {
            if *opened < generation {
                stop.request();
                return false;
            }
            true
        });
    }

    pub(crate) fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub(crate) fn request_shutdown(&self) {
        let mut state = self.lock();
        self.shutdown.store(true, Ordering::Release);
        for (_, stop) in state.stops.drain(..) {
            stop.request();
        }
        self.changed.notify_all();
    }

    pub(crate) fn phase(&self) -> Phase {
        match self.lock().activity {
            Activity::Running {
                feed: Feed::Waiting,
                ..
            } => Phase::WaitingForSource,
            Activity::Running {
                feed: Feed::Live, ..
            } => Phase::Live,
            Activity::Stopping | Activity::Stopped => Phase::Stopped,
            Activity::Exited => Phase::Exited,
        }
    }

    /// Records that the pipeline loop has ended. The camera cannot start
    /// again, and a waiting loop returns [`SourceStep::Shutdown`].
    pub(crate) fn exit(&self) {
        self.lock().activity = Activity::Exited;
        self.changed.notify_all();
    }

    pub(crate) fn set_end_of_stream(&self, end_of_stream: EndOfStream) {
        self.lock().end_of_stream = end_of_stream;
    }

    pub(crate) fn end_of_stream(&self) -> EndOfStream {
        self.lock().end_of_stream
    }

    pub(crate) fn selected(&self) -> Option<SourceName> {
        self.lock().selected.clone()
    }

    /// Whether the camera is on and `name` is the source being read or about
    /// to be read.
    pub(crate) fn is_reading(&self, name: &SourceName) -> bool {
        let state = self.lock();
        let Activity::Running { feed, queued } = &state.activity else {
            return false;
        };
        state.selected.as_ref() == Some(name) && (queued.is_some() || *feed == Feed::Live)
    }

    /// Records `name` as the source to open when the camera starts.
    pub(crate) fn select(&self, name: SourceName) {
        self.lock().selected = Some(name);
    }

    /// Reserves the generation for a source that is about to be opened, with
    /// the signal that tells the source to stop. The slot requests the stop
    /// when a newer generation becomes current or on shutdown.
    pub(crate) fn reserve(&self) -> (SourceGeneration, SourceStop) {
        let mut state = self.lock();
        let generation = state.next_generation();
        let stop = SourceStop::new();
        if self.is_shutdown() {
            stop.request();
        } else {
            state.stops.push((generation, stop.clone()));
        }
        (generation, stop)
    }

    /// Queues an opened source of `generation`, selected as `name`, for the
    /// pipeline to switch to. The current source sees the generation change
    /// and ends.
    pub(crate) fn queue(
        &self,
        source: Box<dyn VideoSource>,
        generation: SourceGeneration,
        name: SourceName,
    ) -> Queued {
        let mut state = self.lock();
        let Activity::Running { queued, .. } = &mut state.activity else {
            state.selected = Some(name);
            return Queued::Stopped(source);
        };
        if generation <= self.generation() {
            return Queued::Superseded(source);
        }
        let replaced = queued
            .replace(QueuedSource { source, generation })
            .map(|old| old.source);
        state.selected = Some(name);
        self.advance(&mut state, generation);
        self.changed.notify_all();
        Queued::Accepted { replaced }
    }

    /// Stops the camera and makes the current source end. Returns whether the
    /// camera was running, and a queued source to drop outside the lock.
    pub(crate) fn stop(&self) -> (bool, Option<Box<dyn VideoSource>>) {
        let mut state = self.lock();
        let next = match &state.activity {
            Activity::Running {
                feed: Feed::Live, ..
            } => Activity::Stopping,
            Activity::Running {
                feed: Feed::Waiting,
                ..
            } => Activity::Stopped,
            Activity::Stopping | Activity::Stopped | Activity::Exited => return (false, None),
        };
        let Activity::Running { queued, .. } = std::mem::replace(&mut state.activity, next) else {
            return (false, None);
        };
        // A generation that no open has, so the current source and every
        // source still opening are out of date.
        let generation = state.next_generation();
        self.advance(&mut state, generation);
        self.changed.notify_all();
        (true, queued.map(|queued| queued.source))
    }

    /// Starts a stopped camera. `opened` is a source that the caller opened
    /// for the selected name, and the pipeline switches to it. Returns
    /// whether the camera was stopped.
    pub(crate) fn start(&self, opened: Option<(Box<dyn VideoSource>, SourceGeneration)>) -> bool {
        let mut state = self.lock();
        if matches!(state.activity, Activity::Running { .. } | Activity::Exited) {
            return false;
        }
        let queued = opened
            .filter(|(_, generation)| *generation > self.generation())
            .map(|(source, generation)| QueuedSource { source, generation });
        if let Some(queued) = &queued {
            self.advance(&mut state, queued.generation);
        }
        state.activity = Activity::Running {
            feed: Feed::Waiting,
            queued,
        };
        self.changed.notify_all();
        true
    }

    pub(crate) fn is_stopped(&self) -> bool {
        !matches!(self.lock().activity, Activity::Running { .. })
    }

    /// Decides what the pipeline loop does next. Blocks while the camera is
    /// stopped and no source is held, and while there is no source at all.
    pub(crate) fn next_step(&self, has_current: bool) -> SourceStep {
        let mut state = self.lock();
        loop {
            if self.is_shutdown() || matches!(state.activity, Activity::Exited) {
                return SourceStep::Shutdown;
            }
            match &mut state.activity {
                Activity::Stopping | Activity::Stopped if has_current => {
                    return SourceStep::Release;
                }
                Activity::Running { queued, .. } => {
                    if let Some(QueuedSource { source, generation }) = queued.take() {
                        return SourceStep::Switch(source, generation);
                    }
                    if has_current {
                        return SourceStep::Read;
                    }
                }
                Activity::Stopping | Activity::Stopped | Activity::Exited => {}
            }
            state = self.wait(state);
        }
    }

    /// Records that the pipeline receives frames. Returns whether that is new.
    pub(crate) fn set_live(&self) -> bool {
        let mut state = self.lock();
        let Activity::Running { feed, .. } = &mut state.activity else {
            return false;
        };
        std::mem::replace(feed, Feed::Live) == Feed::Waiting
    }

    /// Records that the pipeline loop no longer holds a source, because the
    /// source ended or the camera stopped.
    fn drop_feed(state: &mut SourceState) {
        match &mut state.activity {
            Activity::Running { feed, .. } => *feed = Feed::Waiting,
            Activity::Stopping => state.activity = Activity::Stopped,
            Activity::Stopped | Activity::Exited => {}
        }
    }

    /// Records that the pipeline dropped its source because the camera is
    /// stopped.
    pub(crate) fn released(&self) {
        Self::drop_feed(&mut self.lock());
    }

    /// Records that the source of `generation` ended and returns whether the
    /// pipeline waits for another source. It waits when the camera is
    /// stopped, when a replacement is queued, when the source ended because a
    /// newer generation replaced it, or when the pipeline stays alive when
    /// idle. Otherwise the pipeline ends.
    pub(crate) fn ended(&self, generation: SourceGeneration) -> bool {
        let mut state = self.lock();
        Self::drop_feed(&mut state);
        let queued = match &state.activity {
            Activity::Running { queued, .. } => queued.is_some(),
            Activity::Stopping | Activity::Stopped | Activity::Exited => return true,
        };
        queued
            || self.generation() != generation
            || state.end_of_stream == EndOfStream::WaitForSource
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
    #[case::nothing_explains_it(false, false, false, EndOfStream::Exit, false)]
    #[case::replaced_by_a_newer_generation(true, false, false, EndOfStream::Exit, true)]
    #[case::replacement_queued(false, true, false, EndOfStream::Exit, true)]
    #[case::camera_stopped(false, false, true, EndOfStream::Exit, true)]
    #[case::waits_for_another_source(false, false, false, EndOfStream::WaitForSource, true)]
    fn an_ended_source_makes_the_pipeline_wait_only_for_a_reason(
        #[case] newer_generation: bool,
        #[case] queued: bool,
        #[case] stopped: bool,
        #[case] end_of_stream: EndOfStream,
        #[case] waits: bool,
    ) {
        let slot = SourceSlot::default();
        let initial = slot.generation();
        slot.set_end_of_stream(end_of_stream);
        if newer_generation || queued {
            let (generation, _stop) = slot.reserve();
            drop(slot.queue(source(), generation, "cam0".into()));
        }
        if newer_generation {
            let SourceStep::Switch(..) = slot.next_step(false) else {
                panic!("expected the queued source");
            };
        }
        if stopped {
            drop(slot.stop());
        }

        assert_eq!(slot.ended(initial), waits);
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

    /// Each case opens a source and then does something that makes it out of
    /// date before it is queued.
    #[rstest]
    #[case::camera_stopped(|slot: &SourceSlot| drop(slot.stop()), true, "cam1")]
    #[case::newer_source_queued(
        |slot: &SourceSlot| {
            let (newer, _stop) = slot.reserve();
            drop(slot.queue(source(), newer, "cam2".into()));
        },
        false,
        "cam2"
    )]
    fn a_source_that_is_out_of_date_when_it_opens_is_handed_back(
        #[case] meanwhile: fn(&SourceSlot),
        #[case] expect_stopped: bool,
        #[case] selected: &str,
    ) {
        let slot = SourceSlot::default();
        let (generation, _stop) = slot.reserve();
        meanwhile(&slot);

        let queued = slot.queue(source(), generation, "cam1".into());

        let handed_back = match queued {
            Queued::Stopped(_) => Some(true),
            Queued::Superseded(_) => Some(false),
            Queued::Accepted { .. } => None,
        };
        assert_eq!(
            (handed_back, slot.selected()),
            (Some(expect_stopped), Some(SourceName::new(selected)))
        );
    }

    #[test]
    fn stop_signals_are_requested_when_their_generation_is_out_of_date() {
        let slot = SourceSlot::default();
        let (first, first_stop) = slot.reserve();
        drop(slot.queue(source(), first, "cam0".into()));
        let (second, second_stop) = slot.reserve();
        let (_third, third_stop) = slot.reserve();
        let requested = || [&first_stop, &second_stop, &third_stop].map(SourceStop::is_requested);

        drop(slot.queue(source(), second, "cam1".into()));
        let after_switch = requested();
        drop(slot.stop());
        let after_stop = requested();

        assert_eq!(
            (after_switch, after_stop),
            ([true, false, false], [true, true, true])
        );
    }

    #[test]
    fn shutdown_requests_every_stop_signal_including_later_ones() {
        let slot = SourceSlot::default();
        let (_, before) = slot.reserve();
        slot.request_shutdown();
        let (_, after) = slot.reserve();

        assert_eq!((before.is_requested(), after.is_requested()), (true, true));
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
