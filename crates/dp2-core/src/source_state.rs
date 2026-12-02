// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{
    Condvar, Mutex, MutexGuard,
    atomic::{AtomicU64, Ordering},
};

use crate::{EndOfStream, InputPreviewDemand, OutputDevice, SourceName, SourceStop, VideoSource};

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
    /// No frame has arrived from the source yet.
    Waiting,
    Live,
    /// The source ended or failed, as when its camera is unplugged.
    Ended,
}

/// An opened source that the pipeline loop has not taken yet.
struct QueuedSource {
    source: Box<dyn VideoSource>,
    generation: SourceGeneration,
}

/// Whether the camera is on while its input is open. The input stays open
/// with the camera off while a preview lease is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Camera {
    On,
    Off,
}

/// Whether the input is open, and what the pipeline loop has to do with its
/// source.
enum Activity {
    /// The input is open.
    Running {
        feed: Feed,
        queued: Option<QueuedSource>,
        camera: Camera,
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
            camera: Camera::On,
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
    /// The number of preview leases on the input.
    leases: usize,
    /// Whether the camera is switched on and on standby: nothing reads it,
    /// so it has released its input. `start` and `resume_camera` end the
    /// standby, and `stop` switches the camera off.
    standby: bool,
}

impl SourceState {
    fn next_generation(&mut self) -> SourceGeneration {
        self.reserved = SourceGeneration(self.reserved.0 + 1);
        self.reserved
    }
}

/// Why the camera starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Start {
    /// The user switched the camera on.
    Requested,
    /// Something reads a camera on standby. A camera in any other state
    /// stays as it is, so a wake never undoes a stop.
    Wake,
}

impl Start {
    fn applies_to(self, state: &SourceState) -> bool {
        self == Self::Requested || state.standby
    }
}

/// Proof that a transition may have changed the camera's phase. The status
/// derives the camera's state from the phase, so the caller has to publish
/// the state after the transition, which [`PhaseChanged::publish`] records.
#[must_use = "publish the camera's state after a transition that can change the phase"]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PhaseChanged(());

impl PhaseChanged {
    /// Publishes the camera's state with `publish`.
    pub(crate) fn publish(self, publish: impl FnOnce()) {
        let Self(()) = self;
        publish();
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

/// What [`SourceSlot::lease`] found.
pub(crate) enum LeaseTaken {
    /// The input is open already, or the pipeline loop has ended.
    InputOpen,
    /// The camera is off and its input is closed. The caller opens
    /// `selected`, if there is one, and passes it to
    /// [`SourceSlot::preview`].
    InputClosed { selected: Option<SourceName> },
}

/// Whether the camera is on and whether the pipeline receives frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Stopped,
    /// The camera is switched on and nothing reads it, so it has released
    /// its input.
    Standby,
    WaitingForSource,
    Live,
    Exited,
}

/// The pipeline's source state and the condition variable that the pipeline
/// loop waits on.
#[derive(Default)]
pub(crate) struct SourceSlot {
    state: Mutex<SourceState>,
    changed: Condvar,
    current: AtomicU64,
    input_preview: InputPreviewDemand,
    pub(crate) shutdown: SourceStop,
}

impl SourceSlot {
    pub(crate) fn new(shutdown: SourceStop, input_preview: InputPreviewDemand) -> Self {
        Self {
            input_preview,
            shutdown,
            ..Self::default()
        }
    }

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
        self.shutdown.is_requested()
    }

    pub(crate) fn request_shutdown(&self) {
        self.shutdown.request();
        let mut state = self.lock();
        for (_, stop) in state.stops.drain(..) {
            stop.request();
        }
        self.changed.notify_all();
    }

    pub(crate) fn phase(&self) -> Phase {
        let state = self.lock();
        match state.activity {
            Activity::Running {
                camera: Camera::Off,
                ..
            }
            | Activity::Stopping
            | Activity::Stopped
                if state.standby =>
            {
                Phase::Standby
            }
            Activity::Running {
                camera: Camera::Off,
                ..
            }
            | Activity::Stopping
            | Activity::Stopped => Phase::Stopped,
            Activity::Running {
                feed: Feed::Waiting | Feed::Ended,
                ..
            } => Phase::WaitingForSource,
            Activity::Running {
                feed: Feed::Live, ..
            } => Phase::Live,
            Activity::Exited => Phase::Exited,
        }
    }

    /// Records that the pipeline loop has ended. The camera cannot start
    /// again, and a waiting loop returns [`SourceStep::Shutdown`].
    pub(crate) fn exit(&self) -> PhaseChanged {
        self.lock().activity = Activity::Exited;
        self.changed.notify_all();
        PhaseChanged(())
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

    /// Whether the input is open and `name` is the source being read or about
    /// to be read.
    pub(crate) fn is_reading(&self, name: &SourceName) -> bool {
        let state = self.lock();
        let Activity::Running { feed, queued, .. } = &state.activity else {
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

    /// Stops the camera. While a preview lease is held the input stays open;
    /// otherwise the current source ends. Returns whether the camera was
    /// running, and a queued source to drop outside the lock.
    pub(crate) fn stop(&self) -> (Option<PhaseChanged>, Option<Box<dyn VideoSource>>) {
        let mut state = self.lock();
        if std::mem::take(&mut state.standby) {
            // A camera on standby has released its input already.
            return (Some(PhaseChanged(())), None);
        }
        self.release_camera(&mut state)
    }

    /// Puts a camera that nothing reads on standby: it stays switched on and
    /// releases its input as [`SourceSlot::stop`] does, and `start` or
    /// `resume_camera` wakes it. Returns whether the camera was running, and
    /// a queued source to drop outside the lock.
    pub(crate) fn stand_by(&self) -> (Option<PhaseChanged>, Option<Box<dyn VideoSource>>) {
        let mut state = self.lock();
        let released = self.release_camera(&mut state);
        if released.0.is_some() {
            state.standby = true;
        }
        released
    }

    /// Whether the camera is switched on and on standby.
    pub(crate) fn is_on_standby(&self) -> bool {
        self.lock().standby
    }

    /// Turns a running camera off. While a preview lease is held the input
    /// stays open; otherwise the current source ends.
    fn release_camera(
        &self,
        state: &mut SourceState,
    ) -> (Option<PhaseChanged>, Option<Box<dyn VideoSource>>) {
        let Activity::Running { camera, .. } = &mut state.activity else {
            return (None, None);
        };
        if *camera == Camera::Off {
            return (None, None);
        }
        if state.leases > 0 {
            *camera = Camera::Off;
            self.changed.notify_all();
            return (Some(PhaseChanged(())), None);
        }
        (Some(PhaseChanged(())), self.close_input(state))
    }

    /// Closes an open input: the current source and every source still
    /// opening end. Returns a queued source to drop outside the lock.
    fn close_input(&self, state: &mut SourceState) -> Option<Box<dyn VideoSource>> {
        let next = match &state.activity {
            Activity::Running {
                feed: Feed::Live, ..
            } => Activity::Stopping,
            Activity::Running {
                feed: Feed::Waiting | Feed::Ended,
                ..
            } => Activity::Stopped,
            Activity::Stopping | Activity::Stopped | Activity::Exited => return None,
        };
        let Activity::Running { queued, .. } = std::mem::replace(&mut state.activity, next) else {
            return None;
        };
        // A generation that no open has, so the current source and every
        // source still opening are out of date.
        let generation = state.next_generation();
        self.advance(state, generation);
        self.changed.notify_all();
        queued.map(|queued| queued.source)
    }

    /// Turns the camera on if its input is open for a preview, and returns
    /// whether it did. The pipeline keeps reading the same source.
    pub(crate) fn resume_camera(
        &self,
        start: Start,
        output: Option<&dyn OutputDevice>,
    ) -> Option<PhaseChanged> {
        let mut guard = self.lock();
        let state = &mut *guard;
        if !start.applies_to(state) {
            return None;
        }
        let Activity::Running { camera, .. } = &mut state.activity else {
            return None;
        };
        if *camera == Camera::On {
            return None;
        }
        if let Some(output) = output {
            output.enable();
        }
        *camera = Camera::On;
        state.standby = false;
        self.changed.notify_all();
        Some(PhaseChanged(()))
    }

    /// Takes a preview lease on the input, which keeps the input open while
    /// the camera is off.
    pub(crate) fn lease(&self) -> LeaseTaken {
        let mut state = self.lock();
        state.leases += 1;
        if state.leases == 1 {
            self.input_preview.set_watched(true);
        }
        match state.activity {
            Activity::Stopping | Activity::Stopped => LeaseTaken::InputClosed {
                selected: state.selected.clone(),
            },
            Activity::Running { .. } | Activity::Exited => LeaseTaken::InputOpen,
        }
    }

    /// Opens the input of a stopped camera with `source`, of `generation`,
    /// for a preview. Returns the source if it is not used, because the input
    /// opened meanwhile, the lease was released, or a newer source exists.
    pub(crate) fn preview(
        &self,
        source: Box<dyn VideoSource>,
        generation: SourceGeneration,
    ) -> Option<Box<dyn VideoSource>> {
        let mut guard = self.lock();
        let state = &mut *guard;
        let closed = matches!(state.activity, Activity::Stopping | Activity::Stopped);
        if state.leases == 0 || !closed || generation <= self.generation() {
            return Some(source);
        }
        self.advance(state, generation);
        state.activity = Activity::Running {
            feed: Feed::Waiting,
            queued: Some(QueuedSource { source, generation }),
            camera: Camera::Off,
        };
        self.changed.notify_all();
        None
    }

    /// Releases a preview lease. When the last lease goes and the camera is
    /// off, the input closes. Returns whether it closed, and a queued source
    /// to drop outside the lock.
    pub(crate) fn unlease(&self) -> (bool, Option<Box<dyn VideoSource>>) {
        let mut guard = self.lock();
        let state = &mut *guard;
        state.leases = state.leases.saturating_sub(1);
        if state.leases == 0 {
            self.input_preview.set_watched(false);
        }
        let camera_off = matches!(
            state.activity,
            Activity::Running {
                camera: Camera::Off,
                ..
            }
        );
        if state.leases > 0 || !camera_off {
            return (false, None);
        }
        (true, self.close_input(state))
    }

    /// Whether the input is open, with the camera on or for a preview.
    pub(crate) fn is_input_open(&self) -> bool {
        matches!(self.lock().activity, Activity::Running { .. })
    }

    /// Starts a stopped camera. `opened` is a source that the caller opened
    /// for the selected name, and the pipeline switches to it. Returns
    /// whether the camera started.
    pub(crate) fn start(
        &self,
        start: Start,
        opened: Option<(Box<dyn VideoSource>, SourceGeneration)>,
        output: Option<&dyn OutputDevice>,
    ) -> Option<PhaseChanged> {
        let mut state = self.lock();
        if !start.applies_to(&state)
            || matches!(state.activity, Activity::Running { .. } | Activity::Exited)
        {
            return None;
        }
        if let Some(output) = output {
            output.enable();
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
            camera: Camera::On,
        };
        state.standby = false;
        self.changed.notify_all();
        Some(PhaseChanged(()))
    }

    /// Whether the camera is off, including while its input is open for a
    /// preview.
    pub(crate) fn is_stopped(&self) -> bool {
        !Self::camera_on(&self.lock())
    }

    fn camera_on(state: &SourceState) -> bool {
        matches!(
            state.activity,
            Activity::Running {
                camera: Camera::On,
                ..
            }
        )
    }

    pub(crate) fn with_current_input<T>(
        &self,
        generation: SourceGeneration,
        record: impl FnOnce() -> T,
    ) -> Option<T> {
        let state = self.lock();
        (self.generation() == generation && matches!(state.activity, Activity::Running { .. }))
            .then(record)
    }

    pub(crate) fn with_current_output<T>(
        &self,
        generation: SourceGeneration,
        publish: impl FnOnce() -> T,
    ) -> Option<T> {
        let state = self.lock();
        // Keep the source lock until the sink accepts the frame. Stop and
        // Start could otherwise run between the check and publication.
        (self.generation() == generation && Self::camera_on(&state)).then(publish)
    }

    /// Decides what the pipeline loop does next. Blocks while the camera is
    /// stopped and no source is held, and while there is no source at all.
    pub(crate) fn next_step(&self, has_current: bool) -> (SourceStep, Option<PhaseChanged>) {
        let mut state = self.lock();
        loop {
            if self.is_shutdown() || matches!(state.activity, Activity::Exited) {
                return (SourceStep::Shutdown, None);
            }
            match &mut state.activity {
                Activity::Stopping | Activity::Stopped if has_current => {
                    return (SourceStep::Release, None);
                }
                Activity::Running { queued, feed, .. } => {
                    if let Some(QueuedSource { source, generation }) = queued.take() {
                        *feed = Feed::Waiting;
                        return (
                            SourceStep::Switch(source, generation),
                            Some(PhaseChanged(())),
                        );
                    }
                    if has_current {
                        return (SourceStep::Read, None);
                    }
                }
                Activity::Stopping | Activity::Stopped | Activity::Exited => {}
            }
            state = self.wait(state);
        }
    }

    /// Records that the pipeline receives frames. Returns whether that is new.
    pub(crate) fn set_live(&self, generation: SourceGeneration) -> Option<PhaseChanged> {
        let mut state = self.lock();
        if self.generation() != generation {
            return None;
        }
        let Activity::Running { feed, .. } = &mut state.activity else {
            return None;
        };
        (std::mem::replace(feed, Feed::Live) != Feed::Live).then_some(PhaseChanged(()))
    }

    /// The selected source, when the camera is on, that source ended, and no
    /// replacement is queued.
    pub(crate) fn lost(&self) -> Option<SourceName> {
        let state = self.lock();
        let lost = matches!(
            state.activity,
            Activity::Running {
                feed: Feed::Ended,
                queued: None,
                camera: Camera::On,
            }
        );
        if !lost {
            return None;
        }
        state.selected.clone()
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
    pub(crate) fn released(&self) -> PhaseChanged {
        Self::drop_feed(&mut self.lock());
        PhaseChanged(())
    }

    /// Records that the source of `generation` ended and returns whether the
    /// pipeline waits for another source. It waits when the camera is
    /// stopped, when a replacement is queued, when the source ended because a
    /// newer generation replaced it, or when the pipeline stays alive when
    /// idle. Otherwise the pipeline ends.
    pub(crate) fn ended(&self, generation: SourceGeneration) -> (bool, PhaseChanged) {
        let mut state = self.lock();
        Self::drop_feed(&mut state);
        let queued = match &mut state.activity {
            Activity::Running { queued, feed, .. } => {
                *feed = Feed::Ended;
                queued.is_some()
            }
            Activity::Stopping | Activity::Stopped | Activity::Exited => {
                return (true, PhaseChanged(()));
            }
        };
        let waits = queued
            || self.generation() != generation
            || state.end_of_stream == EndOfStream::WaitForSource;
        (waits, PhaseChanged(()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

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
            drop(slot.queue(
                source(),
                generation,
                SourceName::new("cam0").expect("a test source has a name"),
            ));
        }
        if newer_generation {
            let (SourceStep::Switch(..), _) = slot.next_step(false) else {
                panic!("expected the queued source");
            };
        }
        if stopped {
            drop(slot.stop());
        }

        assert_eq!(slot.ended(initial), (waits, PhaseChanged(())));
    }

    /// The pipeline may start waiting before or after the request; either
    /// way, the request ends the wait.
    #[test]
    fn a_shutdown_request_ends_a_pipelines_wait() {
        let slot = Arc::new(SourceSlot::default());
        let waiter = Arc::clone(&slot);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let step = waiter.next_step(false);
            let _ = done_tx.send(matches!(step, (SourceStep::Shutdown, None)));
        });

        slot.request_shutdown();
        let woke = done_rx.recv();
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
            drop(slot.queue(source(), newer, SourceName::new("cam2").expect("a test source has a name")));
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

        let queued = slot.queue(
            source(),
            generation,
            SourceName::new("cam1").expect("a test source has a name"),
        );

        let handed_back = match queued {
            Queued::Stopped(_) => Some(true),
            Queued::Superseded(_) => Some(false),
            Queued::Accepted { .. } => None,
        };
        assert_eq!(
            (handed_back, slot.selected()),
            (
                Some(expect_stopped),
                Some(SourceName::new(selected).expect("a test source has a name"))
            )
        );
    }

    #[test]
    fn stop_signals_are_requested_when_their_generation_is_out_of_date() {
        let slot = SourceSlot::default();
        let (first, first_stop) = slot.reserve();
        drop(slot.queue(
            source(),
            first,
            SourceName::new("cam0").expect("a test source has a name"),
        ));
        let (second, second_stop) = slot.reserve();
        let (_third, third_stop) = slot.reserve();
        let requested = || [&first_stop, &second_stop, &third_stop].map(SourceStop::is_requested);

        drop(slot.queue(
            source(),
            second,
            SourceName::new("cam1").expect("a test source has a name"),
        ));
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
        let before = matches!(slot.next_step(true), (SourceStep::Read, None));
        drop(slot.stop());
        let after = matches!(slot.next_step(true), (SourceStep::Release, None));

        assert_eq!((before, after), (true, true));
    }

    /// Returns what a pipeline that holds a source does next, without
    /// blocking.
    fn step_with_source(slot: &SourceSlot) -> &'static str {
        match slot.next_step(true).0 {
            SourceStep::Read => "read",
            SourceStep::Switch(..) => "switch",
            SourceStep::Release => "release",
            SourceStep::Shutdown => "shutdown",
        }
    }

    #[test]
    fn a_camera_on_standby_releases_its_source_and_starts_again() {
        let slot = SourceSlot::default();
        let running = step_with_source(&slot);

        let (on_standby, _) = slot.stand_by();
        let standby = (slot.phase(), slot.is_input_open(), step_with_source(&slot));
        let again = slot.stand_by().0;
        let started = slot.start(Start::Requested, None, None);

        assert_eq!(
            (
                running,
                on_standby.is_some(),
                standby,
                again,
                started.is_some(),
                slot.phase()
            ),
            (
                "read",
                true,
                (Phase::Standby, false, "release"),
                None,
                true,
                Phase::WaitingForSource
            )
        );
    }

    #[test]
    fn a_wake_starts_only_a_camera_on_standby() {
        let slot = SourceSlot::default();
        drop(slot.stop());
        let stopped = (
            slot.start(Start::Wake, None, None).is_some(),
            slot.resume_camera(Start::Wake, None).is_some(),
            slot.phase(),
        );
        let requested = slot.start(Start::Requested, None, None).is_some();
        drop(slot.stand_by());

        let woken = (slot.start(Start::Wake, None, None).is_some(), slot.phase());

        assert_eq!(
            (stopped, requested, woken),
            (
                (false, false, Phase::Stopped),
                true,
                (true, Phase::WaitingForSource)
            )
        );
    }

    #[test]
    fn stopping_a_camera_on_standby_switches_it_off() {
        let slot = SourceSlot::default();
        drop(slot.stand_by());

        let (stopped, _) = slot.stop();

        assert_eq!(
            (stopped.is_some(), slot.phase(), slot.stop().0),
            (true, Phase::Stopped, None)
        );
    }

    #[test]
    fn a_lease_keeps_the_input_of_a_camera_on_standby_open() {
        let slot = SourceSlot::default();
        let _ = slot.lease();

        let (on_standby, _) = slot.stand_by();
        let leased = (slot.phase(), slot.is_input_open());
        let resumed = slot.resume_camera(Start::Requested, None);

        assert_eq!(
            (
                on_standby.is_some(),
                leased,
                resumed.is_some(),
                slot.phase()
            ),
            (true, (Phase::Standby, true), true, Phase::WaitingForSource)
        );
    }

    #[test]
    fn a_lease_keeps_the_input_open_after_stop_until_it_is_released() {
        let slot = SourceSlot::default();
        let taken = slot.lease();

        let (stopped, _) = slot.stop();
        let while_leased = (slot.phase(), slot.is_input_open(), step_with_source(&slot));
        let (closed, _) = slot.unlease();
        let after = (slot.phase(), slot.is_input_open(), step_with_source(&slot));

        assert_eq!(
            (
                matches!(taken, LeaseTaken::InputOpen),
                stopped.is_some(),
                while_leased,
                closed,
                after
            ),
            (
                true,
                true,
                (Phase::Stopped, true, "read"),
                true,
                (Phase::Stopped, false, "release")
            )
        );
    }

    #[test]
    fn starting_a_camera_whose_input_is_open_for_a_preview_keeps_the_source() {
        let slot = SourceSlot::default();
        let _ = slot.lease();
        let _ = slot.stop();

        let resumed = slot.resume_camera(Start::Requested, None);

        assert_eq!(
            (
                resumed.is_some(),
                slot.is_stopped(),
                step_with_source(&slot)
            ),
            (true, false, "read")
        );
    }

    #[test]
    fn a_replacement_is_not_lost_while_it_waits_for_its_first_frame() {
        let slot = SourceSlot::default();
        let (first, _stop) = slot.reserve();
        let _ = slot.queue(
            source(),
            first,
            SourceName::new("cam0").expect("a test source has a name"),
        );
        let _ = slot.next_step(false);
        slot.set_live(first);
        let _ = slot.ended(first);
        let after_ending = slot.lost();

        let (second, _stop) = slot.reserve();
        let _ = slot.queue(
            source(),
            second,
            SourceName::new("cam0").expect("a test source has a name"),
        );
        let while_queued = slot.lost();
        let _ = slot.next_step(false);
        let while_opening = slot.lost();

        assert_eq!(
            (after_ending, while_queued, while_opening),
            (
                Some(SourceName::new("cam0").expect("a test source has a name")),
                None,
                None
            )
        );
    }

    #[test]
    fn a_lease_on_a_stopped_camera_opens_the_selected_source_for_a_preview() {
        let slot = SourceSlot::default();
        slot.select(SourceName::new("cam0").expect("a test source has a name"));
        let _ = slot.stop();

        let taken = slot.lease();
        let selected = match &taken {
            LeaseTaken::InputClosed { selected } => selected.clone(),
            LeaseTaken::InputOpen => None,
        };
        let (generation, _stop) = slot.reserve();
        let unused = slot.preview(source(), generation);

        assert_eq!(
            (
                selected,
                unused.is_none(),
                slot.phase(),
                slot.is_input_open(),
                matches!(slot.next_step(false), (SourceStep::Switch(..), Some(_)))
            ),
            (
                Some(SourceName::new("cam0").expect("a test source has a name")),
                true,
                Phase::Stopped,
                true,
                true
            )
        );
    }

    #[test]
    fn releasing_a_lease_leaves_a_running_camera_alone() {
        let slot = SourceSlot::default();
        let _ = slot.lease();

        let (closed, _) = slot.unlease();

        assert_eq!(
            (closed, slot.phase(), step_with_source(&slot)),
            (false, Phase::WaitingForSource, "read")
        );
    }
}
