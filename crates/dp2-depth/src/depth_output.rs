// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use dp2_core::{DepthError, DeviceDepth, Dimensions, ErrorCause};
use tracing::warn;

use crate::{
    SharedTensor,
    onnx::{SharedDepth, TensorSession},
    pixel_input::PixelValues,
};

/// A buffer on the GPU for a depth map, which a session in another process
/// can write through the buffer's DMA-BUF.
pub(crate) trait OutputBuffer: DeviceDepth {
    /// The buffer's DMA-BUF and size.
    fn shared(&self) -> SharedTensor<'_>;
}

/// The buffers on the GPU that the estimator offers its session for the
/// depth, as `docs/inference-tensors.md` describes.
pub(crate) trait OutputBuffers: Send {
    /// Hands the writer a buffer for a depth map of `dimensions` that no
    /// depth map uses, or `None` when every buffer is in use.
    fn lend(&mut self, dimensions: Dimensions)
    -> Result<Option<Arc<dyn OutputBuffer>>, ErrorCause>;

    /// Takes `buffer` back from the writer, which has finished with it.
    fn take_back(&mut self, buffer: &dyn OutputBuffer) -> Result<(), ErrorCause>;
}

/// The depth of one frame, where the session left it.
pub(crate) enum DepthValues {
    Host(Arc<[f32]>),
    Device(Arc<dyn DeviceDepth>),
}

/// Runs the estimator's session, with a buffer on the GPU for the depth when
/// the session can write one and the process has a GPU that exports them.
pub(crate) struct DepthOutput {
    /// The buffers, until one of their operations fails.
    buffers: Option<Box<dyn OutputBuffers>>,
}

impl DepthOutput {
    /// Uses the process's shared GPU context when it has a hardware device,
    /// and host memory otherwise.
    pub(crate) fn detect() -> Self {
        Self {
            buffers: gpu_buffers(),
        }
    }

    /// Leaves every depth in host memory.
    pub(crate) const fn host() -> Self {
        Self { buffers: None }
    }

    #[cfg(test)]
    pub(crate) fn with(buffers: Box<dyn OutputBuffers>) -> Self {
        Self {
            buffers: Some(buffers),
        }
    }

    /// Runs `session` on `pixels`, and returns the depth and the focal
    /// length in pixels at the model's input size when the graph estimates
    /// it.
    pub(crate) fn infer<S: TensorSession>(
        &mut self,
        session: &mut S,
        pixels: &PixelValues<'_>,
        focal_length_px: Option<f32>,
    ) -> Result<(DepthValues, Option<f32>), DepthError> {
        let Some(buffer) = self.lend(session) else {
            let raw = session.infer_shared(&pixels.view(), pixels.shared(), focal_length_px)?;
            return Ok((DepthValues::Host(raw.values_meters), raw.focal_length_px));
        };
        let ran = session.infer_to_shared(
            &pixels.view(),
            pixels.shared(),
            buffer.shared(),
            focal_length_px,
        );
        let taken_back = self.take_back(buffer.as_ref());
        match ran? {
            SharedDepth::Host(raw) => {
                Ok((DepthValues::Host(raw.values_meters), raw.focal_length_px))
            }
            SharedDepth::Written { focal_length_px } if taken_back => {
                Ok((DepthValues::Device(buffer), focal_length_px))
            }
            // The passes cannot read a buffer that was not taken back, and
            // the host can.
            SharedDepth::Written { focal_length_px } => {
                Ok((DepthValues::Host(buffer.download()), focal_length_px))
            }
        }
    }

    /// A buffer for `session` to write the depth into, when the session
    /// writes shared tensors and a buffer is free.
    fn lend<S: TensorSession>(&mut self, session: &S) -> Option<Arc<dyn OutputBuffer>> {
        if !session.writes_shared_tensors() {
            return None;
        }
        let dimensions = session.graph_spec().input_dimensions;
        match self.buffers.as_mut()?.lend(dimensions) {
            Ok(buffer) => buffer,
            Err(err) => {
                warn!(error = %err, "reading the depth from host memory, because no buffer on the GPU could be lent");
                self.buffers = None;
                None
            }
        }
    }

    /// Takes `buffer` back from the session, and returns whether the passes
    /// can read it.
    fn take_back(&mut self, buffer: &dyn OutputBuffer) -> bool {
        let Some(buffers) = self.buffers.as_mut() else {
            return false;
        };
        match buffers.take_back(buffer) {
            Ok(()) => true,
            Err(err) => {
                warn!(error = %err, "reading the depth from host memory, because a buffer on the GPU could not be taken back");
                self.buffers = None;
                false
            }
        }
    }
}

/// The buffers of the process's shared GPU context, when it has a hardware
/// device.
#[cfg(target_os = "linux")]
fn gpu_buffers() -> Option<Box<dyn OutputBuffers>> {
    dp2_gpu::LazyGpuContext::shared()
        .get()
        .map(|context| Box::new(gpu::GpuBuffers::new(context)) as Box<dyn OutputBuffers>)
}

/// Depth buffers exist only on Linux.
#[cfg(not(target_os = "linux"))]
fn gpu_buffers() -> Option<Box<dyn OutputBuffers>> {
    None
}

#[cfg(target_os = "linux")]
mod gpu {
    use std::sync::Arc;

    use dp2_core::{Dimensions, ErrorCause};
    use dp2_gpu::{DepthBuffer, DepthBufferPool, GpuContext};

    use super::{OutputBuffer, OutputBuffers};
    use crate::SharedTensor;

    impl OutputBuffer for DepthBuffer {
        fn shared(&self) -> SharedTensor<'_> {
            SharedTensor::new(self.dma_buf(), self.byte_len())
        }
    }

    /// A buffer that this pool did not lend.
    #[derive(Debug, thiserror::Error)]
    #[error("the buffer does not come from this pool")]
    struct ForeignBuffer;

    /// Depth buffers of `context`, for depth maps of the most recent
    /// dimensions.
    pub(super) struct GpuBuffers {
        context: Arc<GpuContext>,
        pool: Option<DepthBufferPool>,
    }

    impl GpuBuffers {
        pub(super) fn new(context: &Arc<GpuContext>) -> Self {
            Self {
                context: Arc::clone(context),
                pool: None,
            }
        }
    }

    impl OutputBuffers for GpuBuffers {
        fn lend(
            &mut self,
            dimensions: Dimensions,
        ) -> Result<Option<Arc<dyn OutputBuffer>>, ErrorCause> {
            let pool = match self.pool.take() {
                Some(pool) if pool.dimensions() == dimensions => pool,
                _ => DepthBufferPool::new(&self.context, dimensions).map_err(ErrorCause::new)?,
            };
            let lent = self.pool.insert(pool).lend().map_err(ErrorCause::new)?;
            Ok(lent.map(|buffer| buffer as Arc<dyn OutputBuffer>))
        }

        fn take_back(&mut self, buffer: &dyn OutputBuffer) -> Result<(), ErrorCause> {
            let lent = buffer.as_any().downcast_ref::<DepthBuffer>();
            let (Some(pool), Some(buffer)) = (self.pool.as_mut(), lent) else {
                return Err(ErrorCause::new(ForeignBuffer));
            };
            pool.take_back(buffer).map_err(ErrorCause::new)
        }
    }
}

#[cfg(test)]
pub(crate) mod fakes {
    use std::{
        any::Any,
        fs::File,
        os::fd::AsFd,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use dp2_core::{DeviceDepth, Dimensions, ErrorCause, testing::FakeDeviceDepth};

    use super::{OutputBuffer, OutputBuffers};
    use crate::SharedTensor;

    /// What [`FakeBuffers`] do when the estimator asks for a buffer.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Lending {
        /// A buffer whose depth is 2 metres everywhere.
        Lends,
        /// Every buffer is in use.
        Exhausted,
        /// The GPU fails.
        Fails,
    }

    /// How often the estimator asked [`FakeBuffers`] for a buffer and gave
    /// one back.
    #[derive(Debug, Default)]
    pub(crate) struct BufferLog {
        lends: AtomicUsize,
        taken_back: AtomicUsize,
    }

    impl BufferLog {
        /// The numbers of requests for a buffer and of buffers given back.
        pub(crate) fn counts(&self) -> (usize, usize) {
            (
                self.lends.load(Ordering::SeqCst),
                self.taken_back.load(Ordering::SeqCst),
            )
        }
    }

    #[derive(Debug, thiserror::Error)]
    #[error("the fake GPU failed")]
    struct FakeGpuError;

    #[derive(Debug)]
    struct FakeBuffer {
        depth: FakeDeviceDepth,
        file: Arc<File>,
    }

    impl DeviceDepth for FakeBuffer {
        fn len(&self) -> usize {
            self.depth.len()
        }

        fn download(&self) -> Arc<[f32]> {
            self.depth.download()
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    impl OutputBuffer for FakeBuffer {
        fn shared(&self) -> SharedTensor<'_> {
            SharedTensor::new(self.file.as_fd(), self.depth.len() * size_of::<f32>())
        }
    }

    /// Buffers in host memory, with `/dev/null` in place of a DMA-BUF.
    pub(crate) struct FakeBuffers {
        lending: Lending,
        file: Arc<File>,
        log: Arc<BufferLog>,
    }

    impl FakeBuffers {
        pub(crate) fn new(lending: Lending) -> std::io::Result<(Self, Arc<BufferLog>)> {
            let log = Arc::new(BufferLog::default());
            let buffers = Self {
                lending,
                file: Arc::new(File::open("/dev/null")?),
                log: Arc::clone(&log),
            };
            Ok((buffers, log))
        }
    }

    impl OutputBuffers for FakeBuffers {
        fn lend(
            &mut self,
            dimensions: Dimensions,
        ) -> Result<Option<Arc<dyn OutputBuffer>>, ErrorCause> {
            self.log.lends.fetch_add(1, Ordering::SeqCst);
            match self.lending {
                Lending::Lends => Ok(Some(Arc::new(FakeBuffer {
                    depth: FakeDeviceDepth::new(vec![2.0; dimensions.pixel_count()]),
                    file: Arc::clone(&self.file),
                }))),
                Lending::Exhausted => Ok(None),
                Lending::Fails => Err(ErrorCause::new(FakeGpuError)),
            }
        }

        fn take_back(&mut self, _buffer: &dyn OutputBuffer) -> Result<(), ErrorCause> {
            self.log.taken_back.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }
}
