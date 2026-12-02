// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fmt::Display,
    sync::{Arc, Mutex, PoisonError, Weak},
};

use dp2_core::{
    OutputPreviewWatch, PipelineController, PreviewOutput, PreviewStage, PreviewWidth, VideoFrame,
};
use tokio_util::task::TaskTracker;

use crate::{Dp2ServiceError, PreviewStreamInfo, types::PreviewReply, work::DeferredDrop};

#[derive(Default)]
pub(crate) struct PreviewOutputs {
    input: Mutex<Weak<PreviewPublisher>>,
    output: Mutex<Weak<PreviewPublisher>>,
}

impl PreviewOutputs {
    pub(crate) fn lease(
        &self,
        stage: PreviewStage,
        background: TaskTracker,
    ) -> Arc<PreviewPublisher> {
        let slot = match stage {
            PreviewStage::Input => &self.input,
            PreviewStage::Output => &self.output,
        };
        let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(publisher) = slot.upgrade() {
            return publisher;
        }

        let publisher = Arc::new(PreviewPublisher {
            stage,
            live: Mutex::new(None),
            output_watch: Mutex::new(None),
            background,
        });
        *slot = Arc::downgrade(&publisher);
        publisher
    }
}

struct LivePreview {
    info: PreviewStreamInfo,
    output: PreviewOutput,
    last_frame: Weak<VideoFrame>,
}

pub(crate) struct PreviewPublisher {
    stage: PreviewStage,
    live: Mutex<Option<LivePreview>>,
    /// The publisher's watch of the output preview, which makes the effects
    /// render the thumbnails that an output stream publishes. It starts with
    /// the first frame and lasts as long as the publisher.
    output_watch: Mutex<Option<OutputPreviewWatch>>,
    background: TaskTracker,
}

impl PreviewPublisher {
    pub(crate) fn publish(
        &self,
        controller: &PipelineController,
    ) -> Result<PreviewReply, Dp2ServiceError> {
        if self.stage == PreviewStage::Output {
            self.output_watch
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert_with(|| controller.watch_output_preview());
        }
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(frame) = controller.preview_source_frame(self.stage) else {
            *live = None;
            return Ok(PreviewReply {
                frame: None,
                stream: None,
            });
        };

        let dimensions = PreviewWidth::THUMBNAIL
            .dimensions(frame.dimensions())
            .map_err(preview_failure)?;
        let size = dimensions.into();
        if live.as_ref().is_none_or(|node| node.info.size != size) {
            *live = None;
            let factory = controller.preview_output().ok_or_else(no_preview_output)?;
            let output = factory
                .open(self.stage, dimensions)
                .map_err(preview_failure)?;
            *live = Some(LivePreview {
                info: PreviewStreamInfo {
                    serial: output.serial,
                    size,
                },
                output,
                last_frame: Weak::new(),
            });
        }

        let node = live.as_mut().expect("the preview node is open");
        let current = Arc::downgrade(&frame);
        if !node.last_frame.ptr_eq(&current) {
            node.output
                .sink
                .publish_frame(&frame)
                .map_err(preview_failure)?;
            node.last_frame = current;
        }
        Ok(PreviewReply {
            frame: None,
            stream: Some(node.info),
        })
    }
}

impl Drop for PreviewPublisher {
    fn drop(&mut self) {
        let live = self
            .live
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        drop(DeferredDrop::new(live, self.background.clone()));
    }
}

pub(crate) fn no_preview_output() -> Dp2ServiceError {
    preview_failure("the daemon has no preview stream publisher")
}

fn preview_failure(error: impl Display) -> Dp2ServiceError {
    Dp2ServiceError::PreviewFailed {
        message: error.to_string(),
    }
}
