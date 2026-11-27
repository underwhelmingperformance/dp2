// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fs,
    num::NonZeroU32,
    path::Path,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use dp2_core::{Dimensions, ErrorCause, FrameRate, PixelFormat, SourceStop, VideoFrame};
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

/// Plays local video containers with GStreamer. An `appsink` receives each
/// scaled frame when it is due, and a segment seek loops the file.
#[derive(Debug, Clone, Copy, Default)]
pub struct GstVideoPlayer;

impl VideoPlayer for GstVideoPlayer {
    fn play(
        &self,
        path: &Path,
        dimensions: Dimensions,
        on_event: PlaybackCallback,
    ) -> Result<Playback, PipeWireError> {
        CancellablePlayer(SourceStop::new()).play(path, dimensions, on_event)
    }
}

impl GstVideoPlayer {
    pub(crate) fn cancellable(shutdown: SourceStop) -> impl VideoPlayer {
        CancellablePlayer(shutdown)
    }
}

struct CancellablePlayer(SourceStop);

impl VideoPlayer for CancellablePlayer {
    fn play(
        &self,
        path: &Path,
        dimensions: Dimensions,
        on_event: PlaybackCallback,
    ) -> Result<Playback, PipeWireError> {
        let shutdown = &self.0;
        if shutdown.is_requested() {
            return Err(VideoDecodeError::Cancelled.into());
        }
        gst::init().map_err(setup)?;
        let play_error = |source: ErrorCause| VideoDecodeError::Play {
            path: path.to_path_buf(),
            source,
        };
        if !fs::metadata(path)
            .map_err(|err| play_error(ErrorCause::new(err)))?
            .is_file()
        {
            return Err(play_error(ErrorCause::new(NotRegularFile)).into());
        }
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
        let (pipeline, container_accepted) = file_pipeline(&uri, &scale, &sink)?;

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

        let bus = pipeline.bus().ok_or_else(|| setup(MissingBus))?;
        let mut stop = PlaybackStop {
            pipeline: pipeline.clone(),
            bus_thread: None,
        };
        let prerolled = wait_for_preroll(&pipeline, &bus, path, shutdown);
        if shutdown.is_requested() {
            return Err(VideoDecodeError::Cancelled.into());
        }
        if container_accepted.get() != Some(&true) {
            return Err(VideoDecodeError::UnsupportedContainer {
                path: path.to_path_buf(),
            }
            .into());
        }
        prerolled?;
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
        if seek_to_start(&pipeline, gst::SeekFlags::FLUSH).is_err()
            || pipeline.set_state(gst::State::Playing).is_err()
        {
            return Err(play_error(bus_error(&bus)).into());
        }

        if shutdown.is_requested() {
            return Err(VideoDecodeError::Cancelled.into());
        }

        let bus_thread = thread::Builder::new()
            .name("dp2-video".into())
            .spawn({
                let pipeline = pipeline.clone();
                move || follow_bus(&pipeline, &bus, &on_event)
            })
            .map_err(setup)?;
        stop.bus_thread = Some(bus_thread);
        Ok(Playback::new(frame_rate, stop))
    }
}

fn wait_for_preroll(
    pipeline: &gst::Pipeline,
    bus: &gst::Bus,
    path: &Path,
    shutdown: &SourceStop,
) -> Result<(), VideoDecodeError> {
    let wake = bus.clone();
    let _registration = shutdown.register(move || {
        let message = gst::message::Application::new(gst::Structure::new_empty(STOP_MESSAGE));
        let _ = wake.post(message);
    });

    let deadline = Instant::now() + Duration::from_secs(30);
    let play_error = |source| VideoDecodeError::Play {
        path: path.to_path_buf(),
        source,
    };
    pipeline
        .set_state(gst::State::Paused)
        .map_err(|_| play_error(bus_error(bus)))?;
    loop {
        if shutdown.is_requested() {
            return Err(VideoDecodeError::Cancelled);
        }
        match pipeline.state(gst::ClockTime::ZERO).0 {
            Ok(gst::StateChangeSuccess::Success | gst::StateChangeSuccess::NoPreroll) => {
                return Ok(());
            }
            Err(_) => return Err(play_error(bus_error(bus))),
            Ok(gst::StateChangeSuccess::Async) => {}
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        let timeout = gst::ClockTime::try_from(remaining).unwrap_or(gst::ClockTime::MAX);
        let Some(message) = bus.timed_pop_filtered(
            timeout,
            &[
                gst::MessageType::AsyncDone,
                gst::MessageType::Error,
                gst::MessageType::Application,
            ],
        ) else {
            return Err(play_error(ErrorCause::new(PrerollTimeout)));
        };
        if let gst::MessageView::Error(error) = message.view() {
            return Err(play_error(gstreamer_error(error)));
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("the video did not become ready within 30 seconds")]
struct PrerollTimeout;

fn file_pipeline(
    uri: &str,
    scale: &gst::Element,
    sink: &gst_app::AppSink,
) -> Result<(gst::Pipeline, Arc<OnceLock<bool>>), VideoDecodeError> {
    // URI playback can follow redirects from container metadata. Only this
    // filesrc opens a URI, and decodebin receives its bytes through pads.
    let source = gst::ElementFactory::make("filesrc")
        .build()
        .map_err(setup)?;
    source
        .dynamic_cast_ref::<gst::URIHandler>()
        .ok_or_else(|| setup(MissingFileHandler))?
        .set_uri(uri)
        .map_err(setup)?;
    let containers: gst::Caps = concat!(
        "video/webm; video/x-matroska; video/quicktime; video/x-msvideo; ",
        "application/ogg; video/ogg; video/mpegts; video/mpeg, systemstream=(boolean)true"
    )
    .parse()
    .map_err(setup)?;
    let decoder = gst::ElementFactory::make("decodebin")
        .property(
            "caps",
            gst::Caps::builder("video/x-raw").any_features().build(),
        )
        .property("expose-all-streams", false)
        .build()
        .map_err(setup)?;

    let container_accepted = Arc::new(OnceLock::new());
    decoder.connect("autoplug-continue", false, {
        let container_accepted = Arc::clone(&container_accepted);
        move |args| {
            // The first caps come from decodebin's input typefinder, before
            // it adds any demuxer or decoder.
            let accepted = container_accepted.get_or_init(|| {
                args[2]
                    .get::<gst::Caps>()
                    .is_ok_and(|caps| caps.is_subset(&containers))
            });
            Some(accepted.to_value())
        }
    });
    decoder.connect("autoplug-sort", false, |args| {
        let mut allowed = gst::glib::ValueArray::new(std::iter::empty::<gst::ElementFactory>());
        if let Ok(factories) = args[3].get::<gst::glib::ValueArray>() {
            for value in factories.as_slice() {
                if value
                    .get::<gst::ElementFactory>()
                    .is_ok_and(|factory| local_factory(&factory))
                {
                    allowed.append_value(value);
                }
            }
        }
        Some(allowed.to_value())
    });
    let target = scale.static_pad("sink").ok_or_else(|| setup(MissingPad))?;
    let linked = target.clone();
    decoder.connect_pad_added({
        let container_accepted = Arc::clone(&container_accepted);
        move |_, pad| {
            if container_accepted.get() == Some(&true) && !target.is_linked() {
                let _ = pad.link(&target);
            }
        }
    });
    decoder.connect_no_more_pads(move |decoder| {
        if !linked.is_linked() {
            gst::element_error!(
                decoder,
                gst::StreamError::WrongType,
                ("the container has no decodable video")
            );
        }
    });

    let pipeline = gst::Pipeline::new();
    pipeline
        .add_many([&source, &decoder, scale, sink.upcast_ref()])
        .map_err(setup)?;
    source.link(&decoder).map_err(setup)?;
    scale.link(sink).map_err(setup)?;
    Ok((pipeline, container_accepted))
}

fn local_factory(factory: &gst::ElementFactory) -> bool {
    use gst::ElementFactoryType as Kind;

    if factory.uri_type() == gst::URIType::Src
        || factory.has_type(Kind::SRC)
        || factory.klass().split('/').any(|class| class == "Bin")
    {
        return false;
    }

    if factory.has_type(Kind::DEMUXER) {
        return matches!(
            factory.name().as_str(),
            "matroskademux" | "qtdemux" | "avidemux" | "oggdemux" | "tsdemux" | "mpegpsdemux"
        );
    }
    factory.has_type(Kind::DECODER) || factory.has_type(Kind::PARSER)
}

#[derive(Debug, thiserror::Error)]
#[error("the path does not refer to a regular file")]
struct NotRegularFile;

#[derive(Debug, thiserror::Error)]
#[error("filesrc cannot open a file URI")]
struct MissingFileHandler;

/// The scaler has no `sink` pad.
#[derive(Debug, thiserror::Error)]
#[error("videoconvertscale has no sink pad")]
struct MissingPad;

/// The pipeline has no bus.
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
            gst::MessageView::Error(error) => Some(gstreamer_error(error)),
            _ => None,
        })
        .unwrap_or_else(|| ErrorCause::new(NoErrorReported))
}

fn gstreamer_error(error: &gst::message::Error) -> ErrorCause {
    ErrorCause::new(GstreamerError {
        message: error
            .debug()
            .map_or_else(|| error.error().to_string(), |debug| debug.to_string()),
        source: error.error(),
    })
}

/// Seeks `pipeline` back to the start of the file. After a segment seek, the
/// pipeline posts a segment-done message at the end of the file and keeps the
/// stream open, so the next seek continues without a gap.
fn seek_to_start(
    pipeline: &gst::Pipeline,
    flags: gst::SeekFlags,
) -> Result<(), gst::glib::BoolError> {
    pipeline.seek(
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
fn follow_bus(pipeline: &gst::Pipeline, bus: &gst::Bus, on_event: &Mutex<PlaybackCallback>) {
    while let Some(message) = bus.timed_pop(gst::ClockTime::NONE) {
        match message.view() {
            gst::MessageView::SegmentDone(_) => {
                if seek_to_start(pipeline, gst::SeekFlags::empty()).is_err() {
                    warn!("could not loop a published video");
                }
            }
            gst::MessageView::Eos(_) => {
                if seek_to_start(pipeline, gst::SeekFlags::FLUSH).is_err() {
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
    pipeline: gst::Pipeline,
    bus_thread: Option<JoinHandle<()>>,
}

impl Drop for PlaybackStop {
    fn drop(&mut self) {
        // A pipeline that goes to NULL flushes its bus and drops new messages,
        // so the bus thread is stopped first.
        if let Some(bus_thread) = self.bus_thread.take() {
            let stop = gst::message::Application::new(gst::Structure::new_empty(STOP_MESSAGE));
            let _ = self.pipeline.post_message(stop);
            let _ = bus_thread.join();
        }
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use assert_matches::assert_matches;
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::m3u(b"#EXTM3U\n#EXTINF:1,Clip\nclip.webm\n")]
    #[case::hls(b"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nclip.ts\n#EXT-X-ENDLIST\n")]
    #[case::dash(b"<?xml version=\"1.0\"?><MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\"></MPD>")]
    fn manifests_are_rejected_even_with_a_video_extension(
        #[case] bytes: &[u8],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("manifest.webm");
        fs::write(&path, bytes)?;

        assert_matches!(
            GstVideoPlayer.play(&path, Dimensions::new(64, 48)?, Box::new(|_| {})).err(),
            Some(PipeWireError::Decode(VideoDecodeError::UnsupportedContainer { path: rejected }))
                if rejected == path
        );
        Ok(())
    }

    #[rstest]
    #[case::webm("vp8enc ! webmmux")]
    #[case::quicktime("jpegenc ! qtmux")]
    fn local_video_plays_and_loops_without_a_video_extension(
        #[case] mux: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        gst::init()?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("clip");
        let dimensions = Dimensions::new(64, 48)?;
        let encoder = gst::parse::launch(&format!(
            "videotestsrc num-buffers=2 ! video/x-raw,width=64,height=48,framerate=30/1 ! {mux} ! filesink name=output"
        ))?
        .downcast::<gst::Pipeline>()
        .expect("the fixture uses several elements");
        encoder
            .by_name("output")
            .expect("the fixture has a file sink")
            .set_property(
                "location",
                path.to_str().expect("the temporary path is UTF-8"),
            );
        let bus = encoder.bus().expect("a pipeline has a bus");
        encoder.set_state(gst::State::Playing)?;
        let complete = bus.timed_pop_filtered(
            gst::ClockTime::from_seconds(5),
            &[gst::MessageType::Eos, gst::MessageType::Error],
        );
        encoder.set_state(gst::State::Null)?;
        let result = complete.as_ref().map(|message| message.view());
        assert_matches!(result, Some(gst::MessageView::Eos(_)));

        let (send, receive) = mpsc::channel();
        let playback = GstVideoPlayer.play(
            &path,
            dimensions,
            Box::new(move |event| {
                let _ = send.send(event);
            }),
        )?;
        let frames = (0..3)
            .map(|_| {
                let PlaybackEvent::Frame(frame) = receive.recv_timeout(Duration::from_secs(5))?
                else {
                    panic!("the video ended while it should have been looping");
                };
                Ok((frame.sequence(), frame.dimensions(), frame.format()))
            })
            .collect::<Result<Vec<_>, mpsc::RecvTimeoutError>>()?;
        assert_eq!(
            (playback.frame_rate(), frames),
            (
                FrameRate::new(30, 1).expect("30 fps is valid"),
                vec![
                    (1, dimensions, PixelFormat::Rgba8),
                    (2, dimensions, PixelFormat::Rgba8),
                    (3, dimensions, PixelFormat::Rgba8)
                ]
            )
        );
        Ok(())
    }
}
