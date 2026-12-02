// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::time::Duration;

use dp2_core::{
    CameraDemand, CameraState, EstimatorRelease, OutputPreviewDemand, PipelineController,
};
use tokio::{task::JoinHandle, time::Instant};
use tracing::warn;

/// What reads the frames that the virtual camera publishes.
#[derive(Clone, Default)]
pub(super) struct Readers {
    /// Whether an application reads the camera's PipeWire node.
    pub(super) camera: CameraDemand,
    /// The clients that watch the output preview.
    pub(super) previews: OutputPreviewDemand,
}

impl Readers {
    fn any(&self) -> bool {
        self.camera.is_reading() || self.previews.is_watched()
    }
}

/// Starts the task that puts the camera on standby while nothing reads it,
/// and asks for `release` while the camera publishes no frames.
pub(super) fn spawn(
    controller: &PipelineController,
    readers: Readers,
    release: EstimatorRelease,
) -> JoinHandle<()> {
    tokio::spawn(follow_readers(controller.clone(), readers, move || {
        release.request();
    }))
}

/// Puts the camera on standby once nothing has read its frames for the
/// status's `standby_after`, and wakes it when a reader appears. Calls
/// `release_model` once the camera has published no frames for the status's
/// `release_model_after`, and again after each further delay, so a model
/// that was installed in between is released too. A delay that changes
/// applies at once. Returns when shutdown is requested.
async fn follow_readers(
    controller: PipelineController,
    readers: Readers,
    release_model: impl Fn(),
) {
    let mut camera = readers.camera.subscribe();
    let mut previews = readers.previews.subscribe();
    let mut status = controller.subscribe_status();
    let mut sources = controller.subscribe_sources();
    let shutdown = controller.shutdown_signal();
    let mut unread_since = None;
    let mut quiet_since = None;
    loop {
        let now = controller.status();
        let read = readers.any();
        if read && now.state == CameraState::Standby {
            wake(&controller).await;
        }
        let publishing = matches!(
            now.state,
            CameraState::Streaming | CameraState::WaitingForModel
        );
        let instant = Instant::now();
        unread_since = (!read && publishing).then(|| unread_since.unwrap_or(instant));
        quiet_since = (!publishing).then(|| quiet_since.unwrap_or(instant));

        tokio::select! {
            biased;
            () = shutdown.requested() => return,
            () = camera.changed() => {}
            () = previews.changed() => {}
            () = status.changed() => {}
            // A wake fails while the selected camera is unplugged. The list
            // of sources changes when the camera returns.
            () = sources.changed() => {}
            () = reached(unread_since, now.standby_after.delay()) => {
                stand_by(&controller).await;
                unread_since = None;
            }
            () = reached(quiet_since, now.release_model_after.delay()) => {
                release_model();
                quiet_since = Some(Instant::now());
            }
        }
    }
}

/// Waits until `delay` after `since`. Never returns when either is `None`.
async fn reached(since: Option<Instant>, delay: Option<Duration>) {
    match since.zip(delay) {
        Some((since, delay)) => tokio::time::sleep_until(since + delay).await,
        None => std::future::pending().await,
    }
}

async fn wake(controller: &PipelineController) {
    let controller = controller.clone();
    match tokio::task::spawn_blocking(move || controller.wake()).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => warn!(error = %err, "could not start the camera for its reader"),
        Err(err) => warn!(error = %err, "the task that wakes the camera failed"),
    }
}

async fn stand_by(controller: &PipelineController) {
    let controller = controller.clone();
    if let Err(err) = tokio::task::spawn_blocking(move || controller.stand_by()).await {
        warn!(error = %err, "the task that puts the camera on standby failed");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dp2_core::{
        ChangeSubscription, Dimensions, DynamicVideoSource, EffectConfig, EffectRegistry,
        IdleDelay, Pipeline, PixelFormat, SinkInfo, SourceTarget, VideoFrame,
        testing::{FakeClock, FakeDepthEstimator, FakeSourceFactory, SpyVideoSink},
    };
    use pretty_assertions::assert_eq;
    use rstest::rstest;
    use tokio::sync::mpsc;

    use super::*;

    const STANDBY: Duration = Duration::from_secs(10);
    const SHORTLY_BEFORE_STANDBY: Duration = Duration::from_secs(9);
    const RELEASE: Duration = Duration::from_secs(300);

    type TestPipeline = Pipeline<DynamicVideoSource, SpyVideoSink, FakeDepthEstimator, FakeClock>;

    /// A controller whose camera `cam0` has delivered a frame, so the camera
    /// publishes video, and the pipeline that reads the camera.
    fn streaming_camera() -> Result<(PipelineController, TestPipeline), Box<dyn std::error::Error>>
    {
        let dimensions = Dimensions::new(2, 1)?;
        let frames = (0..4)
            .map(|sequence| {
                VideoFrame::packed(dimensions, PixelFormat::Rgb8, 0, sequence, vec![0; 6])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let factory = FakeSourceFactory::new();
        factory.register_frames("cam0", "Camera", frames);
        let controller = PipelineController::builder(
            EffectRegistry::with_builtin_effects(),
            EffectConfig::Passthrough,
            SinkInfo {
                name: "out".into(),
                description: "Out".into(),
            },
        )
        .sources(Arc::new(factory))
        .standby_after(IdleDelay::After(STANDBY))
        .release_model_after(IdleDelay::After(RELEASE))
        .build()?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        let mut pipeline = Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("out", "Out"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        );
        pipeline.step()?;
        Ok((controller, pipeline))
    }

    /// The task with the test's delays, and the times, since the task
    /// started, at which it asked for the model's release.
    fn follow(
        controller: &PipelineController,
        readers: &Readers,
    ) -> (JoinHandle<()>, mpsc::UnboundedReceiver<Duration>) {
        let (report, releases) = mpsc::unbounded_channel();
        let started = Instant::now();
        let following = tokio::spawn(follow_readers(
            controller.clone(),
            readers.clone(),
            move || {
                let _ = report.send(started.elapsed());
            },
        ));
        (following, releases)
    }

    async fn wait_for(
        changes: &mut ChangeSubscription,
        controller: &PipelineController,
        state: CameraState,
    ) {
        while controller.status().state != state {
            changes.changed().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_unread_camera_goes_on_standby_after_the_delay_and_wakes_for_a_reader()
    -> Result<(), Box<dyn std::error::Error>> {
        let (controller, _pipeline) = streaming_camera()?;
        let readers = Readers::default();
        let mut status = controller.subscribe_status();
        let started = Instant::now();
        let (following, _releases) = follow(&controller, &readers);

        wait_for(&mut status, &controller, CameraState::Standby).await;
        let waited = started.elapsed();
        readers.camera.set_reading(true);
        wait_for(&mut status, &controller, CameraState::WaitingForSource).await;

        controller.request_shutdown();
        following.await?;
        assert_eq!(waited, STANDBY);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn a_reader_within_the_delay_postpones_standby() -> Result<(), Box<dyn std::error::Error>>
    {
        let (controller, _pipeline) = streaming_camera()?;
        let readers = Readers::default();
        let mut status = controller.subscribe_status();
        let (following, _releases) = follow(&controller, &readers);

        tokio::time::sleep(SHORTLY_BEFORE_STANDBY).await;
        let watch = readers.previews.watch();
        tokio::time::sleep(STANDBY).await;
        let watched = controller.status().state;
        drop(watch);
        let unwatched = Instant::now();
        wait_for(&mut status, &controller, CameraState::Standby).await;
        let waited = unwatched.elapsed();

        controller.request_shutdown();
        following.await?;
        assert_eq!((watched, waited), (CameraState::Streaming, STANDBY));
        Ok(())
    }

    #[rstest]
    #[case::a_stopped_camera_with_a_reader(true)]
    #[case::a_stopped_camera_that_nothing_reads(false)]
    #[tokio::test(start_paused = true)]
    async fn a_stopped_camera_stays_stopped(
        #[case] reading: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (controller, _pipeline) = streaming_camera()?;
        controller.stop();
        let readers = Readers::default();
        let (following, _releases) = follow(&controller, &readers);

        readers.camera.set_reading(reading);
        tokio::time::sleep(STANDBY * 2).await;
        let state = controller.status().state;

        controller.request_shutdown();
        following.await?;
        assert_eq!(state, CameraState::Stopped);
        Ok(())
    }

    /// The model is released once the camera has published no frames for the
    /// delay, and again after each further delay, which releases a model
    /// that was installed in between.
    #[rstest]
    #[case::on_standby(false, [310, 610])]
    #[case::switched_off(true, [300, 600])]
    #[tokio::test(start_paused = true)]
    async fn a_camera_that_publishes_no_frames_releases_its_model(
        #[case] stopped: bool,
        #[case] expected: [u64; 2],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (controller, _pipeline) = streaming_camera()?;
        if stopped {
            controller.stop();
        }
        let (following, mut releases) = follow(&controller, &Readers::default());

        let times = [releases.recv().await, releases.recv().await];

        controller.request_shutdown();
        following.await?;
        assert_eq!(times, expected.map(|at| Some(Duration::from_secs(at))));
        Ok(())
    }

    /// A delay that changes while the task waits applies from the moment at
    /// which nothing read the camera, which is the start here.
    #[rstest]
    #[case::longer(IdleDelay::from_seconds(Some(30)), Some(30))]
    #[case::shorter(IdleDelay::from_seconds(Some(6)), Some(6))]
    #[case::already_over(IdleDelay::from_seconds(Some(2)), Some(5))]
    #[tokio::test(start_paused = true)]
    async fn a_new_standby_delay_applies_while_the_camera_is_unread(
        #[case] delay: IdleDelay,
        #[case] expected: Option<u64>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (controller, _pipeline) = streaming_camera()?;
        let mut status = controller.subscribe_status();
        let started = Instant::now();
        let (following, _releases) = follow(&controller, &Readers::default());

        tokio::time::sleep(Duration::from_secs(5)).await;
        controller.set_standby_after(delay);
        wait_for(&mut status, &controller, CameraState::Standby).await;
        let waited = started.elapsed();

        controller.request_shutdown();
        following.await?;
        assert_eq!(Some(waited), expected.map(Duration::from_secs));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn a_camera_that_publishes_again_keeps_its_model_for_another_delay()
    -> Result<(), Box<dyn std::error::Error>> {
        let (controller, mut pipeline) = streaming_camera()?;
        let readers = Readers::default();
        let mut status = controller.subscribe_status();
        let (following, mut releases) = follow(&controller, &readers);

        tokio::time::sleep(Duration::from_secs(200)).await;
        readers.camera.set_reading(true);
        wait_for(&mut status, &controller, CameraState::WaitingForSource).await;
        pipeline.step()?;
        readers.camera.set_reading(false);
        let time = releases.recv().await;

        controller.request_shutdown();
        following.await?;
        // Standby begins ten seconds after the reader leaves at 200 seconds.
        assert_eq!(time, Some(Duration::from_secs(510)));
        Ok(())
    }
}
