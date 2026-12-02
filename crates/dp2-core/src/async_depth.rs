// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

use crate::{DepthError, DepthEstimator, DepthMap, VideoFrame, source_state::SourceGeneration};

/// A depth map that an estimator finished, and the frame that it describes.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedDepth {
    /// The sequence number of the frame that the depth map describes.
    pub sequence: u64,
    /// The depth map, or why the estimator failed.
    pub result: Result<DepthMap, DepthError>,
    /// How long the estimator took, when it ran on a thread of its own. The
    /// pipeline times an estimator that finishes inside
    /// [`AsyncDepthEstimator::submit`] with its own clock.
    pub inference: Option<Duration>,
    pub(crate) source_generation: Option<SourceGeneration>,
}

impl CompletedDepth {
    /// Associates an estimation result with the frame submitted for it.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{CompletedDepth, DepthError, Dimensions, PixelFormat, VideoFrame};
    ///
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 7, vec![0; 3])?;
    /// let done = CompletedDepth::new(&frame, Err(DepthError::NoModelLoaded), None);
    /// assert_eq!(done.sequence, 7);
    /// # Ok::<(), dp2_core::FrameError>(())
    /// ```
    #[must_use]
    pub const fn new(
        frame: &VideoFrame,
        result: Result<DepthMap, DepthError>,
        inference: Option<Duration>,
    ) -> Self {
        Self {
            sequence: frame.sequence(),
            result,
            inference,
            source_generation: frame.source_generation(),
        }
    }
}

/// What an [`AsyncDepthEstimator`] did with a frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Submission {
    /// The estimator is still estimating an earlier frame and left this one.
    Busy,
    /// The estimator took the frame and finishes it later.
    Taken,
    /// The estimator took the frame and finishes it later. It no longer
    /// estimates the frame with this sequence number, which it took earlier
    /// and had not started.
    Replaced {
        /// The sequence number of the frame that the estimator gave up.
        sequence: u64,
    },
    /// The estimator finished the frame at once.
    Completed(CompletedDepth),
}

/// Depth estimation that can finish after the pipeline has moved on to later
/// frames, so the camera keeps its own frame rate. Every [`DepthEstimator`]
/// implements this trait and finishes each frame inside
/// [`AsyncDepthEstimator::submit`]. [`ThreadedDepth`] runs a
/// `DepthEstimator` on a thread of its own.
pub trait AsyncDepthEstimator: Send {
    /// Offers `frame` for estimation.
    fn submit(&mut self, frame: &Arc<VideoFrame>) -> Submission;

    /// Returns the result that finished since the last call, if any.
    fn poll(&mut self) -> Option<CompletedDepth>;

    /// Forgets the temporal state that the estimator keeps between frames.
    /// A result for a frame submitted before the reset is discarded.
    fn reset(&mut self);
}

impl<E: DepthEstimator> AsyncDepthEstimator for E {
    /// Estimates `frame` at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     AsyncDepthEstimator, Dimensions, PixelFormat, Submission, VideoFrame,
    ///     testing::FakeDepthEstimator,
    /// };
    ///
    /// let mut estimator = FakeDepthEstimator::constant(2.0, 500.0);
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 7, vec![0; 3])?;
    /// let Submission::Completed(done) = estimator.submit(&Arc::new(frame)) else {
    ///     panic!("an estimator finishes at once")
    /// };
    /// assert_eq!(done.sequence, 7);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn submit(&mut self, frame: &Arc<VideoFrame>) -> Submission {
        Submission::Completed(CompletedDepth::new(frame, self.estimate(frame), None))
    }

    /// Returns `None`, because the estimator finishes inside `submit`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{AsyncDepthEstimator, testing::FakeDepthEstimator};
    ///
    /// assert_eq!(FakeDepthEstimator::constant(2.0, 500.0).poll(), None);
    /// ```
    fn poll(&mut self) -> Option<CompletedDepth> {
        None
    }

    /// Calls [`DepthEstimator::reset`].
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{AsyncDepthEstimator, testing::FakeDepthEstimator};
    ///
    /// let mut estimator = FakeDepthEstimator::constant(2.0, 500.0);
    /// AsyncDepthEstimator::reset(&mut estimator);
    /// assert_eq!(estimator.reset_calls(), 1);
    /// ```
    fn reset(&mut self) {
        DepthEstimator::reset(self);
    }
}

/// What the pipeline has asked of the worker thread of a [`ThreadedDepth`].
#[derive(Default)]
struct Inbox {
    /// The newest frame that the worker has not started.
    next: Option<Arc<VideoFrame>>,
    /// Whether the estimator must reset before its next frame.
    reset: bool,
    /// Whether the estimator is asked to free what it can load again.
    release: bool,
    /// Whether the worker must exit, or has exited.
    stopped: bool,
}

/// What the worker thread does next.
enum Work {
    Estimate(Arc<VideoFrame>),
    Reset,
    Release,
    Stop,
}

/// The inbox of a worker thread, and the condition that wakes the worker
/// when the inbox changes.
#[derive(Default)]
struct Shared {
    inbox: Mutex<Inbox>,
    changed: Condvar,
}

impl Shared {
    fn inbox(&self) -> MutexGuard<'_, Inbox> {
        self.inbox.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until the inbox has work and returns it. A reset comes before
    /// the next frame.
    fn next_work(&self) -> Work {
        let mut inbox = self.inbox();
        loop {
            if inbox.stopped {
                return Work::Stop;
            }
            if std::mem::take(&mut inbox.reset) {
                return Work::Reset;
            }
            // A waiting frame shows that the camera is read again, so the
            // estimator would load at once what a release frees.
            if std::mem::take(&mut inbox.release) && inbox.next.is_none() {
                return Work::Release;
            }
            if let Some(frame) = inbox.next.take() {
                return Work::Estimate(frame);
            }
            inbox = self
                .changed
                .wait(inbox)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Marks the inbox as stopped when the worker exits, including when the
/// estimator panics.
struct StopOnExit(Arc<Shared>);

impl Drop for StopOnExit {
    fn drop(&mut self) {
        self.0.inbox().stopped = true;
    }
}

/// A frame that the worker took and has not finished.
struct Outstanding {
    sequence: u64,
    source_generation: Option<SourceGeneration>,
    /// The number of resets before the pipeline offered the frame.
    epoch: u64,
}

/// Runs a [`DepthEstimator`] on a thread of its own, one frame at a time.
/// While the estimator works on a frame, the worker keeps the newest frame
/// that the pipeline offers, and starts that frame as soon as the estimator
/// finishes.
pub struct ThreadedDepth {
    shared: Arc<Shared>,
    results: mpsc::Receiver<CompletedDepth>,
    worker: Option<thread::JoinHandle<()>>,
    /// The frames that the worker took and has not finished, oldest first.
    /// The worker finishes them in this order.
    outstanding: VecDeque<Outstanding>,
    /// The number of resets so far.
    epoch: u64,
}

impl ThreadedDepth {
    /// Starts a thread that runs `estimator`.
    ///
    /// # Errors
    ///
    /// Returns an error when the thread cannot be created.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ThreadedDepth, testing::FakeDepthEstimator};
    ///
    /// let _depth = ThreadedDepth::spawn(FakeDepthEstimator::constant(2.0, 500.0))?;
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn spawn<E: DepthEstimator + 'static>(mut estimator: E) -> std::io::Result<Self> {
        let shared = Arc::new(Shared::default());
        let (finished, results) = mpsc::channel();
        let inbox = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("dp2-depth".into())
            .spawn(move || {
                let inbox = StopOnExit(inbox);
                loop {
                    match inbox.0.next_work() {
                        Work::Estimate(frame) => {
                            let started = Instant::now();
                            let result = estimator.estimate(&frame);
                            let done = CompletedDepth::new(&frame, result, Some(started.elapsed()));
                            if finished.send(done).is_err() {
                                return;
                            }
                        }
                        Work::Reset => estimator.reset(),
                        Work::Release => estimator.release(),
                        Work::Stop => return,
                    }
                }
            })?;
        Ok(Self {
            shared,
            results,
            worker: Some(worker),
            outstanding: VecDeque::new(),
            epoch: 0,
        })
    }

    /// Returns a handle that asks this thread's estimator to free what it
    /// can load again.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ThreadedDepth, testing::FakeDepthEstimator};
    ///
    /// let depth = ThreadedDepth::spawn(FakeDepthEstimator::constant(2.0, 500.0))?;
    /// depth.releaser().request();
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub fn releaser(&self) -> EstimatorRelease {
        EstimatorRelease {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Returns the result of the oldest outstanding frame, unless the
    /// pipeline offered that frame before a reset.
    fn accept(&mut self, done: CompletedDepth) -> Option<CompletedDepth> {
        let finished = self.outstanding.pop_front()?;
        (finished.epoch == self.epoch).then_some(done)
    }

    /// Forgets the outstanding frames of a worker that has stopped, and
    /// returns the error for the frame that it was estimating.
    fn stop(&mut self) -> Option<CompletedDepth> {
        let interrupted = self.outstanding.pop_front();
        self.outstanding.clear();
        let Outstanding {
            sequence,
            source_generation,
            epoch,
        } = interrupted?;
        (epoch == self.epoch).then_some(CompletedDepth {
            sequence,
            source_generation,
            result: Err(DepthError::EstimatorStopped),
            inference: None,
        })
    }

    /// Waits for the frame that the estimator is working on, and returns its
    /// result. Returns `None` at once when no frame is in progress, and when
    /// the frame in progress was submitted before a reset.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_core::{
    ///     AsyncDepthEstimator, Dimensions, PixelFormat, ThreadedDepth, VideoFrame,
    ///     testing::FakeDepthEstimator,
    /// };
    ///
    /// let mut depth = ThreadedDepth::spawn(FakeDepthEstimator::constant(2.0, 500.0))?;
    /// let frame = VideoFrame::packed(Dimensions::new(1, 1)?, PixelFormat::Rgb8, 0, 7, vec![0; 3])?;
    /// depth.submit(&Arc::new(frame));
    /// assert_eq!(depth.wait().map(|done| done.sequence), Some(7));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn wait(&mut self) -> Option<CompletedDepth> {
        if self.outstanding.is_empty() {
            return None;
        }
        match self.results.recv() {
            Ok(done) => self.accept(done),
            Err(mpsc::RecvError) => self.stop(),
        }
    }
}

/// Asks the estimator of a [`ThreadedDepth`] to free what it can load again,
/// from any thread. Create one with [`ThreadedDepth::releaser`].
#[derive(Clone)]
pub struct EstimatorRelease {
    shared: Arc<Shared>,
}

impl EstimatorRelease {
    /// Asks the estimator for [`DepthEstimator::release`]. The thread calls
    /// it between two frames, and drops the request when a frame is already
    /// waiting.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ThreadedDepth, testing::FakeDepthEstimator};
    ///
    /// let depth = ThreadedDepth::spawn(FakeDepthEstimator::constant(2.0, 500.0))?;
    /// let release = depth.releaser();
    /// release.request();
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn request(&self) {
        self.shared.inbox().release = true;
        self.shared.changed.notify_one();
    }
}

impl Drop for ThreadedDepth {
    fn drop(&mut self) {
        self.shared.inbox().stopped = true;
        self.shared.changed.notify_one();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl AsyncDepthEstimator for ThreadedDepth {
    fn submit(&mut self, frame: &Arc<VideoFrame>) -> Submission {
        let replaced = {
            let mut inbox = self.shared.inbox();
            if inbox.stopped {
                return Submission::Completed(CompletedDepth::new(
                    frame,
                    Err(DepthError::EstimatorStopped),
                    None,
                ));
            }
            inbox.next.replace(Arc::clone(frame))
        };
        self.shared.changed.notify_one();

        // The frame that the worker had not started is the newest
        // outstanding one.
        if replaced.is_some() {
            self.outstanding.pop_back();
        }
        self.outstanding.push_back(Outstanding {
            sequence: frame.sequence(),
            source_generation: frame.source_generation(),
            epoch: self.epoch,
        });
        replaced.map_or(Submission::Taken, |replaced| Submission::Replaced {
            sequence: replaced.sequence(),
        })
    }

    fn poll(&mut self) -> Option<CompletedDepth> {
        while !self.outstanding.is_empty() {
            match self.results.try_recv() {
                Ok(done) => {
                    if let Some(done) = self.accept(done) {
                        return Some(done);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => return self.stop(),
            }
        }
        None
    }

    fn reset(&mut self) {
        self.epoch += 1;
        {
            let mut inbox = self.shared.inbox();
            if inbox.next.take().is_some() {
                self.outstanding.pop_back();
            }
            inbox.reset = true;
        }
        self.shared.changed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{AsyncDepthEstimator, CompletedDepth, Submission, ThreadedDepth};
    use crate::{
        DepthError, DepthEstimator, DepthMap, Dimensions, PixelFormat, VideoFrame,
        testing::FakeDepthEstimator,
    };

    fn frame(sequence: u64) -> Arc<VideoFrame> {
        Arc::new(
            VideoFrame::packed(
                Dimensions::new(1, 1).expect("1x1 is valid"),
                PixelFormat::Rgb8,
                0,
                sequence,
                vec![0; 3],
            )
            .expect("a 1x1 RGB frame"),
        )
    }

    /// The depth map that [`Gated`] returns for frame `sequence`.
    fn depth_of(sequence: u64) -> DepthMap {
        #[expect(clippy::cast_precision_loss, reason = "small test sequences")]
        let value = sequence as f32 + 1.0;
        DepthMap::new(
            Dimensions::new(1, 1).expect("1x1 is valid"),
            vec![value],
            500.0,
        )
        .expect("a 1x1 depth map")
    }

    /// An estimator that reports each frame that it starts, finishes the
    /// frame only when the test opens its gate, and counts its resets.
    struct Gated {
        started: mpsc::Sender<u64>,
        gate: mpsc::Receiver<()>,
        resets: Arc<AtomicUsize>,
    }

    impl DepthEstimator for Gated {
        fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
            let _ = self.started.send(frame.sequence());
            self.gate.recv().map_err(|_| DepthError::NoModelLoaded)?;
            Ok(depth_of(frame.sequence()))
        }

        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The test's end of a [`Gated`] estimator.
    struct Gate {
        open: mpsc::Sender<()>,
        started: mpsc::Receiver<u64>,
    }

    impl Gate {
        /// Lets the estimator finish one frame.
        fn open(&self) {
            self.open.send(()).expect("the worker is running");
        }

        /// Waits until the estimator starts a frame, and returns the frame's
        /// sequence number.
        fn started(&self) -> u64 {
            self.started.recv().expect("the worker is running")
        }
    }

    fn gated() -> (ThreadedDepth, Gate, Arc<AtomicUsize>) {
        let (open, gate) = mpsc::channel();
        let (started, starts) = mpsc::channel();
        let resets = Arc::new(AtomicUsize::new(0));
        let depth = ThreadedDepth::spawn(Gated {
            started,
            gate,
            resets: Arc::clone(&resets),
        })
        .expect("a worker thread");
        (
            depth,
            Gate {
                open,
                started: starts,
            },
            resets,
        )
    }

    /// Removes the measured time, which varies from run to run.
    fn untimed(done: Option<CompletedDepth>) -> Option<CompletedDepth> {
        done.map(|done| CompletedDepth {
            inference: None,
            ..done
        })
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Started(u64),
        Released,
    }

    /// An estimator that reports each frame that it starts and each release,
    /// and finishes a frame only when the test opens its gate.
    struct Releasable {
        events: mpsc::Sender<Event>,
        gate: mpsc::Receiver<()>,
    }

    impl DepthEstimator for Releasable {
        fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
            let _ = self.events.send(Event::Started(frame.sequence()));
            self.gate.recv().map_err(|_| DepthError::NoModelLoaded)?;
            Ok(depth_of(frame.sequence()))
        }

        fn reset(&mut self) {}

        fn release(&mut self) {
            let _ = self.events.send(Event::Released);
        }
    }

    #[test]
    fn a_release_request_reaches_the_estimator_unless_a_frame_waits()
    -> Result<(), Box<dyn std::error::Error>> {
        let (events, seen) = mpsc::channel();
        let (open, gate) = mpsc::channel();
        let mut depth = ThreadedDepth::spawn(Releasable { events, gate })?;
        let release = depth.releaser();

        depth.submit(&frame(1));
        let first = seen.recv()?;
        depth.submit(&frame(2));
        release.request();
        open.send(())?;
        let second = seen.recv()?;
        open.send(())?;
        depth.wait();
        depth.wait();
        release.request();
        let third = seen.recv()?;

        assert_eq!(
            [first, second, third],
            [Event::Started(1), Event::Started(2), Event::Released]
        );
        Ok(())
    }

    #[test]
    fn an_estimator_finishes_inside_submit() {
        let mut estimator = FakeDepthEstimator::constant(2.0, 500.0);

        let submission = estimator.submit(&frame(7));

        assert_eq!(
            submission,
            Submission::Completed(CompletedDepth {
                sequence: 7,
                result: DepthMap::new(Dimensions::new(1, 1).expect("1x1"), vec![2.0], 500.0),
                inference: None,
                source_generation: None,
            })
        );
    }

    #[test]
    fn a_busy_worker_estimates_the_newest_frame_next() {
        let (mut depth, gate, _) = gated();

        let (generation, _) = crate::source_state::SourceSlot::default().reserve();
        let first_frame = frame(1).as_ref().clone().with_source_generation(generation);
        let first_submission = depth.submit(&Arc::new(first_frame));
        let started = gate.started();
        let submissions = [
            first_submission,
            depth.submit(&frame(2)),
            depth.submit(&frame(3)),
        ];
        gate.open();
        let first = untimed(depth.wait());
        gate.open();
        let next = untimed(depth.wait());
        let idle = depth.wait();

        assert_eq!(
            (started, submissions, first, next, idle),
            (
                1,
                [
                    Submission::Taken,
                    Submission::Taken,
                    Submission::Replaced { sequence: 2 },
                ],
                Some(CompletedDepth {
                    sequence: 1,
                    result: Ok(depth_of(1)),
                    inference: None,
                    source_generation: Some(generation),
                }),
                Some(CompletedDepth {
                    sequence: 3,
                    result: Ok(depth_of(3)),
                    inference: None,
                    source_generation: None,
                }),
                None,
            )
        );
    }

    #[test]
    fn a_reset_discards_a_frame_that_the_worker_has_not_started() {
        let (mut depth, gate, resets) = gated();

        depth.submit(&frame(1));
        gate.started();
        depth.submit(&frame(2));
        AsyncDepthEstimator::reset(&mut depth);
        let after_reset = depth.submit(&frame(3));
        gate.open();
        let discarded = depth.wait();
        gate.open();
        let done = untimed(depth.wait());

        assert_eq!(
            (after_reset, discarded, done, resets.load(Ordering::SeqCst)),
            (
                Submission::Taken,
                None,
                Some(CompletedDepth {
                    sequence: 3,
                    result: Ok(depth_of(3)),
                    inference: None,
                    source_generation: None,
                }),
                1,
            )
        );
    }

    #[test]
    fn a_reset_discards_the_frame_in_progress() {
        let (mut depth, gate, resets) = gated();

        depth.submit(&frame(1));
        AsyncDepthEstimator::reset(&mut depth);
        gate.open();
        let discarded = depth.wait();
        depth.submit(&frame(2));
        gate.open();
        let done = untimed(depth.wait());

        assert_eq!(
            (discarded, done, resets.load(Ordering::SeqCst)),
            (
                None,
                Some(CompletedDepth {
                    sequence: 2,
                    result: Ok(depth_of(2)),
                    inference: None,
                    source_generation: None,
                }),
                1,
            )
        );
    }

    #[test]
    fn an_estimator_error_is_the_frame_result() {
        let (mut depth, gate, _) = gated();

        depth.submit(&frame(1));
        drop(gate);
        let failed = untimed(depth.wait());
        let next = depth.submit(&frame(2));

        assert_eq!(
            (failed, next),
            (
                Some(CompletedDepth {
                    sequence: 1,
                    result: Err(DepthError::NoModelLoaded),
                    inference: None,
                    source_generation: None,
                }),
                Submission::Taken,
            )
        );
    }

    /// An estimator that reports that it has started a frame, and then
    /// panics.
    struct Panicking(mpsc::Sender<()>);

    impl DepthEstimator for Panicking {
        fn estimate(&mut self, _: &VideoFrame) -> Result<DepthMap, DepthError> {
            let _ = self.0.send(());
            panic!("the estimator failed")
        }

        fn reset(&mut self) {}
    }

    #[rstest]
    #[case::active(false, Some(CompletedDepth {
        sequence: 1,
        result: Err(DepthError::EstimatorStopped),
        inference: None,
        source_generation: None,
    }))]
    #[case::reset(true, None)]
    fn a_stopped_worker_reports_an_error_for_a_current_request(
        #[case] reset: bool,
        #[case] expected: Option<CompletedDepth>,
    ) {
        let (started, starts) = mpsc::channel();
        let mut depth = ThreadedDepth::spawn(Panicking(started)).expect("a worker thread");

        depth.submit(&frame(1));
        starts.recv().expect("the worker starts the frame");
        if reset {
            depth.reset();
        }
        let failed = depth.wait();
        let next = depth.submit(&frame(2));

        assert_eq!(
            (failed, next),
            (
                expected,
                Submission::Completed(CompletedDepth {
                    sequence: 2,
                    result: Err(DepthError::EstimatorStopped),
                    inference: None,
                    source_generation: None,
                }),
            )
        );
    }
}
