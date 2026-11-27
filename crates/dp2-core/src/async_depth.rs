// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    sync::{Arc, mpsc},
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

/// A request to the worker thread of a [`ThreadedDepth`].
enum Request {
    Estimate(Arc<VideoFrame>),
    Reset,
    Stop,
}

enum InFlight {
    Current {
        sequence: u64,
        source_generation: Option<SourceGeneration>,
    },
    // The worker remains busy until this result is received.
    Discard,
}

/// Runs a [`DepthEstimator`] on a thread of its own, one frame at a time.
pub struct ThreadedDepth {
    requests: mpsc::Sender<Request>,
    results: mpsc::Receiver<CompletedDepth>,
    worker: Option<thread::JoinHandle<()>>,
    in_flight: Option<InFlight>,
    stopped: bool,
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
        let (requests, received) = mpsc::channel::<Request>();
        let (finished, results) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("dp2-depth".into())
            .spawn(move || {
                for request in received {
                    match request {
                        Request::Estimate(frame) => {
                            let started = Instant::now();
                            let result = estimator.estimate(&frame);
                            let done = CompletedDepth::new(&frame, result, Some(started.elapsed()));
                            if finished.send(done).is_err() {
                                return;
                            }
                        }
                        Request::Reset => estimator.reset(),
                        Request::Stop => return,
                    }
                }
            })?;
        Ok(Self {
            requests,
            results,
            worker: Some(worker),
            in_flight: None,
            stopped: false,
        })
    }

    fn accept(&mut self, done: CompletedDepth) -> Option<CompletedDepth> {
        matches!(self.in_flight.take(), Some(InFlight::Current { .. })).then_some(done)
    }

    /// Records that the worker has stopped, and returns the error for the
    /// frame that it was estimating.
    fn stop(&mut self) -> Option<CompletedDepth> {
        self.stopped = true;
        let InFlight::Current {
            sequence,
            source_generation,
        } = self.in_flight.take()?
        else {
            return None;
        };
        Some(CompletedDepth {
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
        self.in_flight.as_ref()?;
        match self.results.recv() {
            Ok(done) => self.accept(done),
            Err(mpsc::RecvError) => self.stop(),
        }
    }
}

impl Drop for ThreadedDepth {
    fn drop(&mut self) {
        let _ = self.requests.send(Request::Stop);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl AsyncDepthEstimator for ThreadedDepth {
    fn submit(&mut self, frame: &Arc<VideoFrame>) -> Submission {
        let stopped = || {
            Submission::Completed(CompletedDepth::new(
                frame,
                Err(DepthError::EstimatorStopped),
                None,
            ))
        };
        if self.stopped {
            return stopped();
        }
        if self.in_flight.is_some() {
            return Submission::Busy;
        }
        let request = Request::Estimate(Arc::clone(frame));
        if self.requests.send(request).is_err() {
            self.stopped = true;
            return stopped();
        }
        self.in_flight = Some(InFlight::Current {
            sequence: frame.sequence(),
            source_generation: frame.source_generation(),
        });
        Submission::Taken
    }

    fn poll(&mut self) -> Option<CompletedDepth> {
        self.in_flight.as_ref()?;
        match self.results.try_recv() {
            Ok(done) => self.accept(done),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => self.stop(),
        }
    }

    fn reset(&mut self) {
        if let Some(in_flight) = &mut self.in_flight {
            *in_flight = InFlight::Discard;
        }
        if !self.stopped {
            let _ = self.requests.send(Request::Reset);
        }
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

    /// An estimator that finishes each frame only when the test sends on
    /// its gate, and counts its resets.
    struct Gated {
        gate: mpsc::Receiver<()>,
        resets: Arc<AtomicUsize>,
    }

    impl DepthEstimator for Gated {
        fn estimate(&mut self, frame: &VideoFrame) -> Result<DepthMap, DepthError> {
            self.gate.recv().map_err(|_| DepthError::NoModelLoaded)?;
            Ok(depth_of(frame.sequence()))
        }

        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn gated() -> (ThreadedDepth, mpsc::Sender<()>, Arc<AtomicUsize>) {
        let (gate, receiver) = mpsc::channel();
        let resets = Arc::new(AtomicUsize::new(0));
        let depth = ThreadedDepth::spawn(Gated {
            gate: receiver,
            resets: Arc::clone(&resets),
        })
        .expect("a worker thread");
        (depth, gate, resets)
    }

    /// Removes the measured time, which varies from run to run.
    fn untimed(done: Option<CompletedDepth>) -> Option<CompletedDepth> {
        done.map(|done| CompletedDepth {
            inference: None,
            ..done
        })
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
    fn a_worker_takes_one_frame_at_a_time() {
        let (mut depth, gate, _) = gated();

        let (generation, _) = crate::source_state::SourceSlot::default().reserve();
        let first_frame = frame(1).as_ref().clone().with_source_generation(generation);
        let first = depth.submit(&Arc::new(first_frame));
        let second = depth.submit(&frame(2));
        gate.send(()).expect("the worker is running");
        let done = untimed(depth.wait());
        let third = depth.submit(&frame(3));

        assert_eq!(
            (first, second, done, third),
            (
                Submission::Taken,
                Submission::Busy,
                Some(CompletedDepth {
                    sequence: 1,
                    result: Ok(depth_of(1)),
                    inference: None,
                    source_generation: Some(generation),
                }),
                Submission::Taken,
            )
        );
    }

    #[test]
    fn a_reset_discards_the_frame_in_progress() {
        let (mut depth, gate, resets) = gated();

        depth.submit(&frame(1));
        AsyncDepthEstimator::reset(&mut depth);
        gate.send(()).expect("the worker is running");
        let discarded = depth.wait();
        depth.submit(&frame(2));
        gate.send(()).expect("the worker is running");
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

    /// An estimator that panics.
    struct Panicking;

    impl DepthEstimator for Panicking {
        fn estimate(&mut self, _: &VideoFrame) -> Result<DepthMap, DepthError> {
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
        let mut depth = ThreadedDepth::spawn(Panicking).expect("a worker thread");

        depth.submit(&frame(1));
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
