// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! The output stream's buffers and the frames that the GPU is writing into
//! them, as `docs/gpu-output-buffers.md` describes. Plain Rust, so the rules
//! are tested without PipeWire or a GPU.

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

/// Whether the GPU has finished a submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FenceStatus {
    Pending,
    Signalled,
    /// The submission ended with an error, as when the device is lost.
    Failed,
}

/// A submission's fence, such as an exported `sync_file`.
pub(crate) trait Fence: Send {
    fn status(&self) -> FenceStatus;

    /// Waits for the fence for at most `timeout`.
    fn wait(&self, timeout: Duration) -> FenceStatus;
}

/// A PipeWire buffer, identified by the address of its `pw_buffer` and by the
/// time PipeWire added it. PipeWire can reuse an address for a new buffer, so
/// the generation tells a new buffer from an earlier buffer at the same
/// address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BufferKey {
    pub(crate) id: usize,
    pub(crate) generation: u64,
}

/// What to do with a buffer once its frame has completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Completion {
    /// Queue the buffer to the consumer.
    Queue(usize),
    /// Drop the frame: PipeWire removed or replaced its buffer.
    Removed(BufferKey),
    /// Drop the frame: the GPU reported an error.
    Failed(BufferKey),
}

/// How long the oldest frame may wait for its fence before the stream stops
/// leasing buffers.
pub(crate) const STALL: Duration = Duration::from_secs(1);

/// How long shutdown waits for all frames in flight.
pub(crate) const SHUTDOWN_WAIT: Duration = Duration::from_secs(1);

struct InFlight<B, F> {
    key: BufferKey,
    fence: F,
    /// Keeps the buffer's memory alive until the GPU has written it.
    _buffer: Arc<B>,
    /// Everything else that the submission reads or writes.
    _keep: Box<dyn Send>,
    submitted: Duration,
}

/// The stream's buffer table and its frames in flight. `B` is a buffer, such
/// as a memfd with its imported GPU memory, and `F` is a fence.
pub(crate) struct OutputBuffers<B, F: Fence> {
    table: HashMap<usize, (u64, Arc<B>)>,
    next_generation: u64,
    in_flight: VecDeque<InFlight<B, F>>,
}

impl<B, F: Fence> OutputBuffers<B, F> {
    pub(crate) fn new() -> Self {
        Self {
            table: HashMap::new(),
            next_generation: 0,
            in_flight: VecDeque::new(),
        }
    }

    /// Adds the buffer that PipeWire added at address `id`.
    pub(crate) fn add(&mut self, id: usize, buffer: B) -> BufferKey {
        self.next_generation += 1;
        let generation = self.next_generation;
        self.table.insert(id, (generation, Arc::new(buffer)));
        BufferKey { id, generation }
    }

    /// Removes the table's reference to buffer `id`. A frame in flight keeps
    /// its own reference until its fence signals.
    pub(crate) fn remove(&mut self, id: usize) {
        self.table.remove(&id);
    }

    /// Leases buffer `id`, which PipeWire has just dequeued, to the frame
    /// thread. Returns `None` for an unknown buffer, and while the oldest frame
    /// has waited longer than [`STALL`] at `now`.
    pub(crate) fn lease(&self, id: usize, now: Duration) -> Option<(BufferKey, Arc<B>)> {
        let stalled = self
            .in_flight
            .front()
            .is_some_and(|oldest| now.saturating_sub(oldest.submitted) > STALL);
        if stalled {
            return None;
        }
        let (generation, buffer) = self.table.get(&id)?;
        Some((
            BufferKey {
                id,
                generation: *generation,
            },
            Arc::clone(buffer),
        ))
    }

    /// Records a frame whose submission writes `buffer` and signals `fence`,
    /// and returns the frames that have completed, oldest first.
    pub(crate) fn submit(
        &mut self,
        key: BufferKey,
        fence: F,
        buffer: Arc<B>,
        keep: Box<dyn Send>,
        now: Duration,
    ) -> Vec<Completion> {
        self.in_flight.push_back(InFlight {
            key,
            fence,
            _buffer: buffer,
            _keep: keep,
            submitted: now,
        });
        self.poll()
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.in_flight.is_empty()
    }

    /// Returns the frames that have completed, oldest first. Submissions on
    /// one queue complete in order, so this stops at the first pending frame.
    pub(crate) fn poll(&mut self) -> Vec<Completion> {
        let mut completed = Vec::new();
        while let Some(oldest) = self.in_flight.front() {
            let status = oldest.fence.status();
            if status == FenceStatus::Pending {
                break;
            }
            let key = oldest.key;
            let current = self
                .table
                .get(&key.id)
                .is_some_and(|(generation, _)| *generation == key.generation);
            // A buffer that PipeWire has removed must not be touched again,
            // whatever its write did.
            completed.push(match (current, status) {
                (false, _) => Completion::Removed(key),
                (true, FenceStatus::Failed) => Completion::Failed(key),
                (true, _) => Completion::Queue(key.id),
            });
            self.in_flight.pop_front();
        }
        completed
    }

    /// Waits at most [`SHUTDOWN_WAIT`] for the frames in flight and drops
    /// them. A frame whose write is still pending is leaked, so its
    /// buffer's memory stays valid while the GPU may still write into it.
    pub(crate) fn shutdown(&mut self) {
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        for frame in self.in_flight.drain(..) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if frame.fence.wait(remaining) == FenceStatus::Pending {
                tracing::warn!(
                    buffer = frame.key.id,
                    "a GPU write did not finish before the stream closed, so its buffer is leaked"
                );
                std::mem::forget(frame);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use pretty_assertions::assert_eq;

    use super::{BufferKey, Completion, Fence, FenceStatus, OutputBuffers, STALL};

    /// A fence whose status the test sets. Waiting signals it, unless it
    /// never signals, as on a hung GPU.
    #[derive(Clone)]
    struct FakeFence(Arc<Mutex<FenceStatus>>, bool);

    impl FakeFence {
        fn new(status: FenceStatus) -> Self {
            Self(Arc::new(Mutex::new(status)), false)
        }

        fn hung() -> Self {
            Self(Arc::new(Mutex::new(FenceStatus::Pending)), true)
        }

        fn set(&self, status: FenceStatus) {
            *self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = status;
        }
    }

    impl Fence for FakeFence {
        fn status(&self) -> FenceStatus {
            *self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        fn wait(&self, _timeout: Duration) -> FenceStatus {
            if self.1 {
                return FenceStatus::Pending;
            }
            self.set(FenceStatus::Signalled);
            FenceStatus::Signalled
        }
    }

    /// A buffer that counts how many of its kind have been dropped, which
    /// tells when its memory would be unmapped.
    struct Probe(Arc<AtomicUsize>);

    impl Drop for Probe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn buffers() -> (OutputBuffers<Probe, FakeFence>, Arc<AtomicUsize>) {
        (OutputBuffers::new(), Arc::new(AtomicUsize::new(0)))
    }

    const NOW: Duration = Duration::from_secs(10);

    #[test]
    fn a_signalled_frame_queues_its_buffer() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");

        let submitted = buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);
        fence.set(FenceStatus::Signalled);
        let polled = buffers.poll();

        assert_eq!(
            (submitted, polled, dropped.load(Ordering::SeqCst)),
            (Vec::new(), vec![Completion::Queue(4)], 0)
        );
    }

    #[test]
    fn an_already_signalled_fence_completes_at_once() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");

        let submitted = buffers.submit(
            key,
            FakeFence::new(FenceStatus::Signalled),
            buffer,
            Box::new(()),
            NOW,
        );

        assert_eq!(submitted, vec![Completion::Queue(4)]);
    }

    #[test]
    fn a_removed_buffer_lives_until_its_frame_completes_and_is_not_queued() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");
        buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);

        buffers.remove(4);
        let while_in_flight = dropped.load(Ordering::SeqCst);
        fence.set(FenceStatus::Signalled);
        let polled = buffers.poll();

        assert_eq!(
            (while_in_flight, polled, dropped.load(Ordering::SeqCst)),
            (0, vec![Completion::Removed(key)], 1)
        );
    }

    #[test]
    fn a_frame_for_a_replaced_buffer_is_not_queued() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");
        buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);

        buffers.remove(4);
        let replacement = buffers.add(4, Probe(Arc::clone(&dropped)));
        fence.set(FenceStatus::Signalled);
        let polled = buffers.poll();

        assert_eq!(
            (polled, replacement == key),
            (vec![Completion::Removed(key)], false)
        );
    }

    #[test]
    fn a_failed_fence_drops_the_frame() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");
        buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);

        fence.set(FenceStatus::Failed);

        assert_eq!(buffers.poll(), vec![Completion::Failed(key)]);
    }

    #[test]
    fn frames_complete_in_submission_order() {
        let (mut buffers, dropped) = buffers();
        buffers.add(1, Probe(Arc::clone(&dropped)));
        buffers.add(2, Probe(Arc::clone(&dropped)));
        let first = FakeFence::new(FenceStatus::Pending);
        let second = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(1, NOW).expect("buffer 1 is known");
        buffers.submit(key, first.clone(), buffer, Box::new(()), NOW);
        let (key, buffer) = buffers.lease(2, NOW).expect("buffer 2 is known");
        buffers.submit(key, second.clone(), buffer, Box::new(()), NOW);

        second.set(FenceStatus::Signalled);
        let early = buffers.poll();
        first.set(FenceStatus::Signalled);
        let both = buffers.poll();

        assert_eq!(
            (early, both),
            (Vec::new(), vec![Completion::Queue(1), Completion::Queue(2)])
        );
    }

    #[test]
    fn a_submission_can_complete_an_older_write_and_leave_its_own_pending() {
        let (mut buffers, dropped) = buffers();
        buffers.add(1, Probe(Arc::clone(&dropped)));
        buffers.add(2, Probe(Arc::clone(&dropped)));
        let first = FakeFence::new(FenceStatus::Pending);
        let second = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(1, NOW).expect("buffer 1 is known");
        buffers.submit(key, first.clone(), buffer, Box::new(()), NOW);
        first.set(FenceStatus::Signalled);

        let (key, buffer) = buffers.lease(2, NOW).expect("buffer 2 is known");
        let completed = buffers.submit(key, second, buffer, Box::new(()), NOW);

        assert_eq!(
            (completed, buffers.has_pending()),
            (vec![Completion::Queue(1)], true)
        );
    }

    #[test]
    fn a_stalled_frame_stops_leasing_until_it_completes() {
        let (mut buffers, dropped) = buffers();
        buffers.add(1, Probe(Arc::clone(&dropped)));
        buffers.add(2, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(1, NOW).expect("buffer 1 is known");
        buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);

        let before = buffers.lease(2, NOW + STALL).map(|(key, _)| key);
        let stalled = buffers
            .lease(2, NOW + STALL + Duration::from_millis(1))
            .map(|(key, _)| key);
        fence.set(FenceStatus::Signalled);
        buffers.poll();
        let after = buffers
            .lease(2, NOW + STALL + Duration::from_millis(1))
            .map(|(key, _)| key);

        let two = Some(BufferKey {
            id: 2,
            generation: 2,
        });
        assert_eq!((before, stalled, after), (two, None, two));
    }

    #[test]
    fn shutdown_waits_for_frames_in_flight_and_releases_them() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");
        buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);
        buffers.remove(4);

        buffers.shutdown();

        assert_eq!(
            (fence.status(), dropped.load(Ordering::SeqCst)),
            (FenceStatus::Signalled, 1)
        );
    }

    #[test]
    fn a_failed_write_into_a_removed_buffer_is_removed() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let fence = FakeFence::new(FenceStatus::Pending);
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");
        buffers.submit(key, fence.clone(), buffer, Box::new(()), NOW);

        buffers.remove(4);
        fence.set(FenceStatus::Failed);

        assert_eq!(buffers.poll(), vec![Completion::Removed(key)]);
    }

    #[test]
    fn shutdown_keeps_the_memory_of_a_write_that_never_finishes() {
        let (mut buffers, dropped) = buffers();
        buffers.add(4, Probe(Arc::clone(&dropped)));
        let (key, buffer) = buffers.lease(4, NOW).expect("buffer 4 is known");
        buffers.submit(key, FakeFence::hung(), buffer, Box::new(()), NOW);
        buffers.remove(4);

        buffers.shutdown();
        drop(buffers);

        assert_eq!(dropped.load(Ordering::SeqCst), 0);
    }
}
