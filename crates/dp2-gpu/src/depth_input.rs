// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use ash::vk;
use dp2_core::{DepthMap, Dimensions};
use zerocopy::IntoBytes;

use crate::{
    GpuContext, GpuError, MemoryPurpose, depth_resample::DepthResampler, resources::HostBuffer,
};

/// The depth values that a pass reads, in metres and in row-major order.
///
/// A pass uploads plain values, which have the frame's size, on every run.
/// It uploads a depth map only when it differs from the map that the pass
/// uploaded last, so frames that use the same depth map do not upload it
/// again. A depth map can have another size than the frame, and the pass
/// then resizes it on the GPU.
///
/// # Examples
///
/// ```
/// use dp2_core::{DepthMap, Dimensions};
/// use dp2_gpu::DepthInput;
///
/// let map = DepthMap::new(Dimensions::new(2, 1)?, vec![1.0, 2.0], 500.0)?;
/// assert!(matches!(DepthInput::from(&map), DepthInput::Map(_)));
/// assert!(matches!(
///     DepthInput::from(&[1.0, 2.0]),
///     DepthInput::Values(_)
/// ));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub enum DepthInput<'a> {
    /// Values that the pass uploads on every run.
    Values(&'a [f32]),
    /// A depth map that the pass uploads when it changes.
    Map(&'a DepthMap),
}

impl<'a> From<&'a [f32]> for DepthInput<'a> {
    fn from(values: &'a [f32]) -> Self {
        Self::Values(values)
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for DepthInput<'a> {
    fn from(values: &'a [f32; N]) -> Self {
        Self::Values(values)
    }
}

impl<'a> From<&'a Vec<f32>> for DepthInput<'a> {
    fn from(values: &'a Vec<f32>) -> Self {
        Self::Values(values)
    }
}

impl<'a> From<&'a DepthMap> for DepthInput<'a> {
    fn from(map: &'a DepthMap) -> Self {
        Self::Map(map)
    }
}

/// What a pass's next submission does before its shaders read the depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DepthChange {
    /// The depth buffer already contains this depth map, so everything that
    /// the pass derived from it is still valid.
    Unchanged,
    /// The values were uploaded at the frame's size.
    Uploaded,
    /// The values were uploaded at the map's own size, and the submission
    /// resizes them with [`FrameDepth::record_resize`].
    Resized,
}

/// The depth values that a pass's shaders read: one `f32` for each pixel of
/// the frame. Values of the frame's size are uploaded as they are. A depth
/// map of another size, which is what an estimator returns, is uploaded at
/// its own size and resized to the frame on the GPU.
pub(crate) struct FrameDepth {
    // Fields drop in this order.
    resampler: Option<DepthResampler>,
    buffer: HostBuffer,
    /// The depth map that the buffer contains, or will contain once the
    /// next submission has run. The clone keeps the map's values alive, so
    /// a later map cannot reuse their memory and pass for this one.
    current: Option<DepthMap>,
    context: Arc<GpuContext>,
    dimensions: Dimensions,
}

impl FrameDepth {
    /// A depth buffer for frames of `dimensions`.
    pub(crate) fn new(context: &Arc<GpuContext>, dimensions: Dimensions) -> Result<Self, GpuError> {
        Ok(Self {
            resampler: None,
            buffer: HostBuffer::new(
                context,
                dimensions.pixel_count() * size_of::<f32>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryPurpose::Upload,
            )?,
            current: None,
            context: Arc::clone(context),
            dimensions,
        })
    }

    /// The buffer that the pass's shaders read.
    pub(crate) const fn buffer(&self) -> vk::Buffer {
        self.buffer.buffer
    }

    /// Uploads `depth` for the next submission, unless the buffer already
    /// contains that depth map, and returns what the submission has to do.
    /// The caller has waited for the submissions that read the buffer.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongDepthLength`] for plain values that do not
    /// have one value for each pixel of the frame, and [`GpuError`] if the
    /// device cannot build the pass that resizes a depth map.
    pub(crate) fn prepare(&mut self, depth: DepthInput<'_>) -> Result<DepthChange, GpuError> {
        let map = match depth {
            DepthInput::Values(values) => {
                let expected = self.dimensions.pixel_count();
                if values.len() != expected {
                    return Err(GpuError::WrongDepthLength {
                        expected,
                        actual: values.len(),
                    });
                }
                self.buffer.write(0, values.as_bytes());
                self.current = None;
                return Ok(DepthChange::Uploaded);
            }
            DepthInput::Map(map) => map,
        };
        if self
            .current
            .as_ref()
            .is_some_and(|current| current.shares_values_with(map))
        {
            return Ok(DepthChange::Unchanged);
        }
        let change = if map.dimensions() == self.dimensions {
            self.buffer.write(0, map.values_meters().as_bytes());
            DepthChange::Uploaded
        } else {
            let reusable = self
                .resampler
                .as_ref()
                .is_some_and(|resampler| resampler.source_dimensions() == map.dimensions());
            if !reusable {
                self.resampler = Some(DepthResampler::new(
                    &self.context,
                    map.dimensions(),
                    self.dimensions,
                    self.buffer.buffer,
                )?);
            }
            if let Some(resampler) = &mut self.resampler {
                resampler.write(map.values_meters());
            }
            DepthChange::Resized
        };
        self.current = Some(map.clone());
        Ok(change)
    }

    /// Records the resize of the depth map that [`FrameDepth::prepare`]
    /// uploaded at its own size. The caller records a barrier between this
    /// write of the buffer and the shaders that read it.
    pub(crate) fn record_resize(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        if let Some(resampler) = &self.resampler {
            resampler.record(device, command_buffer);
        }
    }
}
