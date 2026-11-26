// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    num::NonZeroU32,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    thread::{self, JoinHandle},
};

use dp2_core::{Dimensions, ErrorCause, FrameRate, PixelFormat, VideoFrame};
use gstreamer::{self as gst, prelude::*};
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use tracing::warn;

use crate::{
    PipeWireError, Playback, PlaybackCallback, PlaybackEvent, VideoDecodeError, VideoPlayer,
};

/// The rate at which a video plays when its stream reports no rate.
const FALLBACK_FRAME_RATE: FrameRate =
    FrameRate::whole(NonZeroU32::new(30).expect("30 is not zero"));

/// The name of the message that stops a playback's bus thread.
const STOP_MESSAGE: &str = "dp2-stop";

/// Plays video files with GStreamer. `playbin3` decodes the file, with a
/// hardware decoder where GStreamer has one, and an `appsink` that is
/// synchronised to the pipeline's clock receives each frame, scaled to the
/// import size, when the frame is due. A segment seek back to the start
/// loops the video without a gap.
#[derive(Debug, Clone, Copy, Default)]
pub struct GstVideoPlayer;

impl VideoPlayer for GstVideoPlayer {
    fn play(
        &self,
        path: &Path,
        dimensions: Dimensions,
        on_event: PlaybackCallback,
    ) -> Result<Playback, PipeWireError> {
        gst::init().map_err(setup)?;
        let play_error = |source: ErrorCause| VideoDecodeError::Play {
            path: path.to_path_buf(),
            source,
        };
        let uri = gst::glib::filename_to_uri(path, None)
            .map_err(|err| play_error(ErrorCause::new(err)))?;

        let caps = gst_video::VideoCapsBuilder::new()
            .format(gst_video::VideoFormat::Rgba)
            .width(i32::try_from(dimensions.width()).unwrap_or(i32::MAX))
            .height(i32::try_from(dimensions.height()).unwrap_or(i32::MAX))
            .pixel_aspect_ratio(gst::Fraction::new(1, 1))
            .build();
        let sink = gst_app::AppSink::builder().caps(&caps).sync(true).build();
        let scale = gst::ElementFactory::make("videoconvertscale")
            .property("add-borders", false)
            .build()
            .map_err(setup)?;
        let bin = gst::Bin::new();
        bin.add_many([&scale, sink.upcast_ref()]).map_err(setup)?;
        scale.link(&sink).map_err(setup)?;
        let target = scale.static_pad("sink").ok_or_else(|| setup(MissingPad))?;
        bin.add_pad(&gst::GhostPad::with_target(&target).map_err(setup)?)
            .map_err(setup)?;
        let playbin = gst::ElementFactory::make("playbin3")
            .property("uri", uri.as_str())
            .property("video-sink", &bin)
            .build()
            .map_err(setup)?;
        playbin.set_property_from_str("flags", "video");

        let on_event = Arc::new(Mutex::new(on_event));
        let mut sequence = 0_u64;
        let frames = Arc::clone(&on_event);
        sink.set_callbacks(
            gst_app::AppSinkCallbacks::builder()
                .new_sample(move |sink| {
                    let sample = sink.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                    sequence += 1;
                    if let Some(frame) = frame(&sample, sequence) {
                        send(&frames, PlaybackEvent::Frame(frame));
                    } else {
                        warn!("dropped a video frame that GStreamer could not map");
                    }
                    Ok(gst::FlowSuccess::Ok)
                })
                .build(),
        );

        let bus = playbin.bus().ok_or_else(|| setup(MissingBus))?;
        let mut stop = PlaybackStop {
            playbin: playbin.clone(),
            bus_thread: None,
        };
        if playbin.set_state(gst::State::Paused).is_err()
            || playbin.state(gst::ClockTime::from_seconds(30)).0.is_err()
        {
            return Err(play_error(bus_error(&bus)).into());
        }
        let frame_rate = sink
            .static_pad("sink")
            .and_then(|pad| pad.current_caps())
            .and_then(|caps| gst_video::VideoInfo::from_caps(&caps).ok())
            .and_then(|info| {
                let fps = info.fps();
                FrameRate::new(
                    u32::try_from(fps.numer()).ok()?,
                    u32::try_from(fps.denom()).ok()?,
                )
            })
            .unwrap_or(FALLBACK_FRAME_RATE);
        if seek_to_start(&playbin, gst::SeekFlags::FLUSH).is_err()
            || playbin.set_state(gst::State::Playing).is_err()
        {
            return Err(play_error(bus_error(&bus)).into());
        }

        let bus_thread = thread::Builder::new()
            .name("dp2-video".into())
            .spawn({
                let playbin = playbin.clone();
                move || follow_bus(&playbin, &bus, &on_event)
            })
            .map_err(setup)?;
        stop.bus_thread = Some(bus_thread);
        Ok(Playback::new(frame_rate, stop))
    }
}

/// A playbin's element has no `sink` pad.
#[derive(Debug, thiserror::Error)]
#[error("videoconvertscale has no sink pad")]
struct MissingPad;

/// A playbin has no bus.
#[derive(Debug, thiserror::Error)]
#[error("the GStreamer pipeline has no bus")]
struct MissingBus;

/// GStreamer stopped without reporting an error.
#[derive(Debug, thiserror::Error)]
#[error("GStreamer stopped without reporting an error")]
struct NoErrorReported;

/// GStreamer reported an error.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
struct GstreamerError {
    message: String,
    #[source]
    source: gst::glib::Error,
}

fn setup(error: impl std::error::Error + Send + Sync + 'static) -> VideoDecodeError {
    VideoDecodeError::Setup(ErrorCause::new(error))
}

/// The error that the pipeline reported on `bus`, if any.
fn bus_error(bus: &gst::Bus) -> ErrorCause {
    bus.pop_filtered(&[gst::MessageType::Error])
        .and_then(|message| match message.view() {
            gst::MessageView::Error(error) => Some(ErrorCause::new(GstreamerError {
                message: error
                    .debug()
                    .map_or_else(|| error.error().to_string(), |debug| debug.to_string()),
                source: error.error(),
            })),
            _ => None,
        })
        .unwrap_or_else(|| ErrorCause::new(NoErrorReported))
}

/// Seeks `playbin` back to the start of the file. After a segment seek, the
/// pipeline posts a segment-done message at the end of the file and keeps the
/// stream open, so the next seek continues without a gap.
fn seek_to_start(
    playbin: &gst::Element,
    flags: gst::SeekFlags,
) -> Result<(), gst::glib::BoolError> {
    playbin.seek(
        1.0,
        flags | gst::SeekFlags::SEGMENT,
        gst::SeekType::Set,
        gst::ClockTime::ZERO,
        gst::SeekType::None,
        gst::ClockTime::NONE,
    )
}

/// Passes `event` to the playback's callback.
fn send(on_event: &Mutex<PlaybackCallback>, event: PlaybackEvent) {
    let mut on_event = on_event.lock().unwrap_or_else(PoisonError::into_inner);
    on_event(event);
}

/// Loops the video, and reports the end of playback on an error, until the
/// stop message arrives.
fn follow_bus(playbin: &gst::Element, bus: &gst::Bus, on_event: &Mutex<PlaybackCallback>) {
    while let Some(message) = bus.timed_pop(gst::ClockTime::NONE) {
        match message.view() {
            gst::MessageView::SegmentDone(_) => {
                if seek_to_start(playbin, gst::SeekFlags::empty()).is_err() {
                    warn!("could not loop a published video");
                }
            }
            gst::MessageView::Eos(_) => {
                if seek_to_start(playbin, gst::SeekFlags::FLUSH).is_err() {
                    warn!("could not restart a published video");
                }
            }
            gst::MessageView::Error(error) => {
                warn!(
                    error = %error.error(),
                    debug = ?error.debug(),
                    "a published video stopped"
                );
                send(on_event, PlaybackEvent::Ended);
                return;
            }
            gst::MessageView::Application(application)
                if application
                    .structure()
                    .is_some_and(|structure| structure.name() == STOP_MESSAGE) =>
            {
                return;
            }
            _ => {}
        }
    }
}

/// The frame in `sample`, or `None` when GStreamer cannot map its buffer.
fn frame(sample: &gst::Sample, sequence: u64) -> Option<VideoFrame> {
    let info = gst_video::VideoInfo::from_caps(sample.caps()?).ok()?;
    let buffer = sample.buffer()?;
    let map = buffer.map_readable().ok()?;
    let dimensions = Dimensions::new(info.width(), info.height()).ok()?;
    let stride = usize::try_from(*info.stride().first()?).ok()?;
    let timestamp_ns = buffer.pts().map_or(0, gst::ClockTime::nseconds);
    VideoFrame::new(
        dimensions,
        PixelFormat::Rgba8,
        stride,
        timestamp_ns,
        sequence,
        map.as_slice().to_vec(),
    )
    .ok()
}

/// Stops a playback when it drops.
struct PlaybackStop {
    playbin: gst::Element,
    bus_thread: Option<JoinHandle<()>>,
}

impl Drop for PlaybackStop {
    fn drop(&mut self) {
        // A pipeline that goes to NULL flushes its bus and drops new messages,
        // so the bus thread is stopped first.
        if let Some(bus_thread) = self.bus_thread.take() {
            let stop = gst::message::Application::new(gst::Structure::new_empty(STOP_MESSAGE));
            let _ = self.playbin.post_message(stop);
            let _ = bus_thread.join();
        }
        let _ = self.playbin.set_state(gst::State::Null);
    }
}
