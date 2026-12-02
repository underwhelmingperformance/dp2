// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::time::Duration;

use dp2_core::{CameraDemand, CameraState, OutputPreviewDemand, PipelineController};
use tokio::{task::JoinHandle, time::Instant};
use tracing::warn;

use crate::StandbyAfter;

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

/// Starts the task that puts the camera on standby while nothing reads it.
/// With [`StandbyAfter::Never`] the camera stays on and no task starts.
pub(super) fn spawn(
    controller: &PipelineController,
    readers: Readers,
    after: StandbyAfter,
) -> Option<JoinHandle<()>> {
    match after {
        StandbyAfter::Delay(delay) => Some(tokio::spawn(follow_readers(
            controller.clone(),
            readers,
            delay,
        ))),
        StandbyAfter::Never => None,
    }
}

/// Puts the camera on standby once nothing has read its frames for `delay`,
/// and wakes it when a reader appears. Returns when shutdown is requested.
async fn follow_readers(controller: PipelineController, readers: Readers, delay: Duration) {
    let mut camera = readers.camera.subscribe();
    let mut previews = readers.previews.subscribe();
    let mut status = controller.subscribe_status();
    let mut sources = controller.subscribe_sources();
    let shutdown = controller.shutdown_signal();
    let mut unread_since = None;
    loop {
        let state = controller.status().state;
        let read = readers.any();
        if read && state == CameraState::Standby {
            wake(&controller).await;
        }
        let publishing = matches!(state, CameraState::Streaming | CameraState::WaitingForModel);
        unread_since = (!read && publishing).then(|| unread_since.unwrap_or_else(Instant::now));

        tokio::select! {
            biased;
            () = shutdown.requested() => return,
            () = camera.changed() => {}
            () = previews.changed() => {}
            () = status.changed() => {}
            // A wake fails while the selected camera is unplugged. The list
            // of sources changes when the camera returns.
            () = sources.changed() => {}
            () = reached(unread_since.map(|since| since + delay)) => {
                stand_by(&controller).await;
                unread_since = None;
            }
        }
    }
}

async fn reached(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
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
        ChangeSubscription, Dimensions, DynamicVideoSource, EffectConfig, EffectRegistry, Pipeline,
        PixelFormat, SinkInfo, SourceTarget, VideoFrame,
        testing::{FakeClock, FakeDepthEstimator, FakeSourceFactory, SpyVideoSink},
    };
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    const DELAY: Duration = Duration::from_secs(10);
    const SHORTLY_BEFORE_DELAY: Duration = Duration::from_secs(9);

    /// A controller whose camera `cam0` has delivered a frame, so the camera
    /// publishes video.
    fn streaming_camera() -> Result<PipelineController, Box<dyn std::error::Error>> {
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
        .build()?;
        controller.switch_source(&SourceTarget::named("cam0")?)?;
        Pipeline::new(
            DynamicVideoSource::new(None, controller.clone()),
            SpyVideoSink::new("out", "Out"),
            FakeDepthEstimator::constant(2.0, 500.0),
            FakeClock::with_step(Duration::from_millis(5)),
            controller.clone(),
        )
        .step()?;
        Ok(controller)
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
        let controller = streaming_camera()?;
        let readers = Readers::default();
        let mut status = controller.subscribe_status();
        let started = Instant::now();
        let following = tokio::spawn(follow_readers(controller.clone(), readers.clone(), DELAY));

        wait_for(&mut status, &controller, CameraState::Standby).await;
        let waited = started.elapsed();
        readers.camera.set_reading(true);
        wait_for(&mut status, &controller, CameraState::WaitingForSource).await;

        controller.request_shutdown();
        following.await?;
        assert_eq!(waited, DELAY);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn a_reader_within_the_delay_postpones_standby() -> Result<(), Box<dyn std::error::Error>>
    {
        let controller = streaming_camera()?;
        let readers = Readers::default();
        let mut status = controller.subscribe_status();
        let following = tokio::spawn(follow_readers(controller.clone(), readers.clone(), DELAY));

        tokio::time::sleep(SHORTLY_BEFORE_DELAY).await;
        let watch = readers.previews.watch();
        tokio::time::sleep(DELAY).await;
        let watched = controller.status().state;
        drop(watch);
        let unwatched = Instant::now();
        wait_for(&mut status, &controller, CameraState::Standby).await;
        let waited = unwatched.elapsed();

        controller.request_shutdown();
        following.await?;
        assert_eq!((watched, waited), (CameraState::Streaming, DELAY));
        Ok(())
    }

    #[rstest]
    #[case::a_stopped_camera_with_a_reader(true, CameraState::Stopped)]
    #[case::a_stopped_camera_that_nothing_reads(false, CameraState::Stopped)]
    #[tokio::test(start_paused = true)]
    async fn a_stopped_camera_stays_stopped(
        #[case] reading: bool,
        #[case] expected: CameraState,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let controller = streaming_camera()?;
        controller.stop();
        let readers = Readers::default();
        let following = tokio::spawn(follow_readers(controller.clone(), readers.clone(), DELAY));

        readers.camera.set_reading(reading);
        tokio::time::sleep(DELAY * 2).await;
        let state = controller.status().state;

        controller.request_shutdown();
        following.await?;
        assert_eq!(state, expected);
        Ok(())
    }
}
