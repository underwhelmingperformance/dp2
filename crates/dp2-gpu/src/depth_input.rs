// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::{DepthMap, Dimensions};
use zerocopy::IntoBytes;

use crate::{
    FrameLayout, GpuContext, GpuError, MemoryPurpose,
    depth_resample::DepthResampler,
    motion::{MotionCompensator, record_stage_barrier},
    resources::HostBuffer,
};

/// The depth values that a pass reads, in metres and in row-major order.
///
/// A pass uploads plain values, which have the frame's size, on every run.
/// It uploads a depth map only when it differs from the map that the pass
/// uploaded last, so frames that use the same depth map do not upload it
/// again. A depth map can have another size than the frame, and the pass
/// then resizes it on the GPU.
///
/// A tracked depth map describes an earlier frame than the frame that the
/// pass runs on. The pass estimates the motion between the two frames and
/// moves the map by it, as `docs/motion-compensated-depth.md` describes.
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
    /// A depth map that the pass moves to the frame that it runs on.
    Tracked {
        /// The map, which says which frame it describes with
        /// [`DepthMap::frame_sequence`]. A map that does not say it is used
        /// as it is.
        map: &'a DepthMap,
        /// The sequence number of the frame that the pass runs on.
        frame: u64,
    },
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
    /// resizes them with [`FrameDepth::record_update`].
    Resized,
    /// The submission moves the map to the frame with
    /// [`FrameDepth::record_update`], and resizes it afterwards when
    /// `resized` is set. `map_changed` is whether the map differs from the
    /// map that the previous submission moved.
    Moved { map_changed: bool, resized: bool },
}

impl DepthChange {
    /// Whether the pass has to derive again what it derives from a depth
    /// map as a whole, such as the subject's depth. A map that only moved
    /// keeps those values.
    pub(crate) const fn map_changed(self) -> bool {
        match self {
            Self::Unchanged => false,
            Self::Uploaded | Self::Resized => true,
            Self::Moved { map_changed, .. } => map_changed,
        }
    }

    /// Whether the submission writes the depth buffer on the GPU, so that
    /// the pass's shaders need a barrier before they read it.
    pub(crate) const fn writes_buffer(self) -> bool {
        matches!(self, Self::Resized | Self::Moved { .. })
    }
}

/// The depth values that a pass's shaders read: one `f32` for each pixel of
/// the frame. Values of the frame's size are uploaded as they are. A depth
/// map of another size, which is what an estimator returns, is uploaded at
/// its own size and resized to the frame on the GPU. A tracked depth map is
/// moved to the frame first.
pub(crate) struct FrameDepth {
    // Fields drop in this order.
    motion: Option<MotionCompensator>,
    resampler: Option<DepthResampler>,
    buffer: HostBuffer,
    /// The depth map that the buffer contains, or will contain once the
    /// next submission has run. The clone keeps the map's values alive, so
    /// a later map cannot reuse their memory and pass for this one.
    current: Option<DepthMap>,
    /// Whether the buffer contains `current` moved to a frame. A pass that
    /// then asks for the map as it is has to write the buffer again.
    moved: bool,
    context: Arc<GpuContext>,
    dimensions: Dimensions,
    /// The layout of the frames that the pass runs on, or `None` for a pass
    /// without frames, which uses a tracked map as it is.
    frames: Option<FrameLayout>,
}

impl FrameDepth {
    /// A depth buffer for frames of `dimensions`. `frames` is the layout of
    /// the frames whose motion the pass can follow.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        dimensions: Dimensions,
        frames: Option<FrameLayout>,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            motion: None,
            resampler: None,
            buffer: HostBuffer::new(
                context,
                dimensions.pixel_count() * size_of::<f32>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryPurpose::Upload,
            )?,
            current: None,
            moved: false,
            context: Arc::clone(context),
            dimensions,
            frames,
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
    /// device cannot build the pass that resizes or moves a depth map.
    pub(crate) fn prepare(&mut self, depth: DepthInput<'_>) -> Result<DepthChange, GpuError> {
        match depth {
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
                self.moved = false;
                Ok(DepthChange::Uploaded)
            }
            DepthInput::Map(map) => self.prepare_map(map),
            DepthInput::Tracked { map, frame } => match self.frames.zip(map.frame_sequence()) {
                Some((layout, reference)) => self.prepare_moved(map, layout, frame, reference),
                None => self.prepare_map(map),
            },
        }
    }

    /// Whether the buffer or the passes that write it already have `map`.
    fn has(&self, map: &DepthMap) -> bool {
        self.current
            .as_ref()
            .is_some_and(|current| current.shares_values_with(map))
    }

    /// Makes sure that the resampler reads maps of `map`'s dimensions.
    /// Returns whether it was built again.
    fn fit_resampler(&mut self, map: &DepthMap) -> Result<bool, GpuError> {
        let reusable = self
            .resampler
            .as_ref()
            .is_some_and(|resampler| resampler.source_dimensions() == map.dimensions());
        if !reusable {
            // The compensator writes into the resampler's buffer, so it
            // goes first.
            self.motion = None;
            self.resampler = Some(DepthResampler::new(
                &self.context,
                map.dimensions(),
                self.dimensions,
                self.buffer.buffer,
            )?);
        }
        Ok(!reusable)
    }

    /// Prepares the buffer to contain `map` as it is.
    fn prepare_map(&mut self, map: &DepthMap) -> Result<DepthChange, GpuError> {
        if self.has(map) && !self.moved {
            return Ok(DepthChange::Unchanged);
        }
        let change = if map.dimensions() == self.dimensions {
            self.buffer.write(0, map.values_meters().as_bytes());
            DepthChange::Uploaded
        } else {
            self.fit_resampler(map)?;
            if let Some(resampler) = &mut self.resampler {
                resampler.write(map.values_meters());
            }
            DepthChange::Resized
        };
        self.current = Some(map.clone());
        self.moved = false;
        Ok(change)
    }

    /// Prepares the buffer to contain `map`, which describes the frame with
    /// the sequence number `reference`, moved to the frame with the sequence
    /// number `frame`.
    fn prepare_moved(
        &mut self,
        map: &DepthMap,
        layout: FrameLayout,
        frame: u64,
        reference: u64,
    ) -> Result<DepthChange, GpuError> {
        let resized = map.dimensions() != self.dimensions;
        let target = if resized {
            self.fit_resampler(map)?;
            self.resampler
                .as_ref()
                .map_or(self.buffer.buffer, DepthResampler::source_buffer)
        } else {
            self.buffer.buffer
        };
        let reusable = self
            .motion
            .as_ref()
            .is_some_and(|motion| motion.map_dimensions() == map.dimensions());
        if !reusable {
            self.motion = Some(MotionCompensator::new(
                &self.context,
                self.dimensions,
                layout == FrameLayout::Bgra8,
                map.dimensions(),
                target,
            )?);
        }
        let map_changed = !(reusable && self.moved && self.has(map));
        if let Some(motion) = &mut self.motion {
            if map_changed {
                motion.write_map(map.values_meters());
            }
            motion.prepare(frame, reference);
        }
        self.current = Some(map.clone());
        self.moved = true;
        Ok(DepthChange::Moved {
            map_changed,
            resized,
        })
    }

    /// Points the pass that moves depth maps at the pixels of the frame
    /// that the next submission runs on.
    ///
    /// # Safety
    ///
    /// No submission that uses this depth buffer may be pending, and
    /// `pixels` must be a live storage buffer of the pass's device with the
    /// pixels of a frame of the pass's dimensions, which lives until the
    /// next submission has finished.
    pub(crate) unsafe fn set_source(&self, device: &ash::Device, pixels: vk::Buffer) {
        if let Some(motion) = &self.motion {
            // SAFETY: the caller guarantees what the compensator requires.
            unsafe { motion.set_source(device, pixels) };
        }
    }

    /// Records what `change` says that the submission does to the depth
    /// buffer: the move of a tracked map and the resize of a map of another
    /// size. The caller records a barrier between these writes of the buffer
    /// and the shaders that read it.
    pub(crate) fn record_update(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        change: DepthChange,
    ) {
        let resized = match change {
            DepthChange::Unchanged | DepthChange::Uploaded => return,
            DepthChange::Resized => true,
            DepthChange::Moved { resized, .. } => {
                if let Some(motion) = &self.motion {
                    motion.record(device, command_buffer);
                }
                if resized {
                    record_stage_barrier(device, command_buffer);
                }
                resized
            }
        };
        if let (true, Some(resampler)) = (resized, &self.resampler) {
            resampler.record(device, command_buffer);
        }
    }
}
