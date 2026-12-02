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
/// then resizes it on the GPU. A depth map whose values are in a
/// `DepthBuffer` of the pass's device is read where it is, and its values
/// never reach host memory.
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
    /// The submission copies the values, which have the frame's size, from
    /// the map's buffer on the device with [`FrameDepth::record_update`].
    Copied,
    /// The values have the map's own size, in the resampler's buffer or in
    /// the map's buffer on the device, and the submission resizes them with
    /// [`FrameDepth::record_update`].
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
            Self::Uploaded | Self::Copied | Self::Resized => true,
            Self::Moved { map_changed, .. } => map_changed,
        }
    }

    /// Whether the submission writes the depth buffer on the GPU, so that
    /// the pass's shaders need a barrier before they read it.
    pub(crate) const fn writes_buffer(self) -> bool {
        matches!(self, Self::Copied | Self::Resized | Self::Moved { .. })
    }
}

/// The buffer with `map`'s values, when they are in a buffer of `context`'s
/// device.
#[cfg(target_os = "linux")]
fn device_values(context: &Arc<GpuContext>, map: &DepthMap) -> Option<vk::Buffer> {
    map.device()?
        .as_any()
        .downcast_ref::<crate::DepthBuffer>()
        .filter(|buffer| Arc::ptr_eq(buffer.context(), context))
        .map(crate::DepthBuffer::buffer)
}

/// Depth buffers exist only on Linux, so a map's values are never in one.
#[cfg(not(target_os = "linux"))]
const fn device_values(_context: &Arc<GpuContext>, _map: &DepthMap) -> Option<vk::Buffer> {
    None
}

/// A copy of a depth map's values from the map's buffer on the device into
/// the buffer that a pass's shaders read. Only a map that has the frame's
/// size and is used as it is needs the copy, because every descriptor set of
/// a pass binds that buffer. The resampler and the motion pass read a map's
/// buffer where it is.
#[derive(Debug, Clone, Copy)]
struct DeviceCopy {
    source: vk::Buffer,
    target: vk::Buffer,
    bytes: vk::DeviceSize,
}

impl DeviceCopy {
    /// Records the copy, and a barrier between it and the shaders that read
    /// the target.
    fn record(self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let regions = [vk::BufferCopy::default().size(self.bytes)];
        let barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)];
        // SAFETY: the command buffer is recording. Both buffers have at
        // least `bytes` bytes and the usage that a copy needs. The pass
        // keeps the target, and the depth map that `FrameDepth::current`
        // keeps has the source, until the submission has finished.
        unsafe {
            device.cmd_copy_buffer(command_buffer, self.source, self.target, &regions);
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barriers,
                &[],
                &[],
            );
        }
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
    /// The copy that the next submission makes of `current`'s values.
    copy: Option<DeviceCopy>,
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
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                MemoryPurpose::Upload,
            )?,
            current: None,
            moved: false,
            copy: None,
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
        self.copy = None;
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
            DepthInput::Map(map) => self.prepare_map(map, device_values(&self.context, map)),
            DepthInput::Tracked { map, frame } => {
                let device = device_values(&self.context, map);
                match self.frames.zip(map.frame_sequence()) {
                    Some((layout, reference)) => {
                        self.prepare_moved(map, device, layout, frame, reference)
                    }
                    None => self.prepare_map(map, device),
                }
            }
        }
    }

    /// Makes the next submission copy `map`'s values from `source` into
    /// `target`.
    fn copy_from(&mut self, map: &DepthMap, source: vk::Buffer, target: vk::Buffer) {
        self.copy = Some(DeviceCopy {
            source,
            target,
            bytes: (map.dimensions().pixel_count() * size_of::<f32>()) as vk::DeviceSize,
        });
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

    /// Prepares the buffer to contain `map` as it is. `device` is the buffer
    /// of this pass's device with the map's values, when they are in one.
    fn prepare_map(
        &mut self,
        map: &DepthMap,
        device: Option<vk::Buffer>,
    ) -> Result<DepthChange, GpuError> {
        if self.has(map) && !self.moved {
            return Ok(DepthChange::Unchanged);
        }
        let resized = map.dimensions() != self.dimensions;
        if resized {
            self.fit_resampler(map)?;
        }
        let change = match (device, resized, &mut self.resampler) {
            (source, true, Some(resampler)) => {
                // SAFETY: the caller has waited for the submissions that
                // use the resampler. A buffer in `source` has `map`'s
                // values, and `self.current` keeps the map until the next
                // call that replaces it, which waits again first.
                unsafe { resampler.read_from(self.context.device(), source) };
                if source.is_none() {
                    resampler.write(map.values_meters());
                }
                DepthChange::Resized
            }
            (Some(source), ..) => {
                self.copy_from(map, source, self.buffer.buffer);
                DepthChange::Copied
            }
            (None, ..) => {
                self.buffer.write(0, map.values_meters().as_bytes());
                DepthChange::Uploaded
            }
        };
        self.current = Some(map.clone());
        self.moved = false;
        Ok(change)
    }

    /// Prepares the buffer to contain `map`, which describes the frame with
    /// the sequence number `reference`, moved to the frame with the sequence
    /// number `frame`. `device` is the buffer of this pass's device with the
    /// map's values, when they are in one.
    fn prepare_moved(
        &mut self,
        map: &DepthMap,
        device: Option<vk::Buffer>,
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
        if map_changed {
            self.read_moved_map(map, device, resized);
        }
        if let Some(motion) = &mut self.motion {
            motion.prepare(frame, reference);
        }
        self.current = Some(map.clone());
        self.moved = true;
        Ok(DepthChange::Moved {
            map_changed,
            resized,
        })
    }

    /// Makes the motion pass read `map` from `device`, or from its own
    /// buffer with the map's values uploaded when the map is in host memory.
    /// With `resized`, the resampler reads what the motion pass wrote.
    fn read_moved_map(&mut self, map: &DepthMap, device: Option<vk::Buffer>, resized: bool) {
        if let (true, Some(resampler)) = (resized, &self.resampler) {
            // SAFETY: the caller of `prepare` has waited for the
            // submissions that use the resampler, which reads its own
            // buffer again.
            unsafe { resampler.read_from(self.context.device(), None) };
        }
        let Some(motion) = &mut self.motion else {
            return;
        };
        // SAFETY: the caller of `prepare` has waited for the submissions
        // that use the motion pass. A buffer in `device` has `map`'s values,
        // and `self.current` keeps the map until the next call that
        // replaces it, which waits again first.
        unsafe { motion.read_map_from(self.context.device(), device) };
        if device.is_none() {
            motion.write_map(map.values_meters());
        }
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
    /// buffer: the copy of a map of the frame's size from its buffer on the
    /// device, the move of a tracked map and the resize of a map of another
    /// size. The caller
    /// records a barrier between these writes of the buffer and the shaders
    /// that read it.
    pub(crate) fn record_update(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        change: DepthChange,
    ) {
        if let Some(copy) = self.copy {
            copy.record(device, command_buffer);
        }
        let resized = match change {
            DepthChange::Unchanged | DepthChange::Uploaded | DepthChange::Copied => return,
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

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::pass::Submission;

    /// Depths in metres that differ from pixel to pixel and from one `seed`
    /// to the next.
    fn depths(dimensions: Dimensions, seed: u8) -> Vec<f32> {
        (0..dimensions.pixel_count())
            .map(|index| {
                0.5 + f32::from(seed) + f32::from(u8::try_from(index % 251).unwrap_or(0)) / 16.0
            })
            .collect()
    }

    /// A pass's depth buffer for frames of one size, with what a test needs
    /// to run submissions on it.
    struct Rig {
        context: Arc<GpuContext>,
        depth: FrameDepth,
        pixels: HostBuffer,
        submission: Submission,
    }

    impl Rig {
        fn new(frame: Dimensions) -> Result<Self, GpuError> {
            let context = GpuContext::new()?;
            Ok(Self {
                depth: FrameDepth::new(&context, frame, Some(FrameLayout::Rgba8))?,
                pixels: HostBuffer::new(
                    &context,
                    frame.pixel_count() * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    MemoryPurpose::Upload,
                )?,
                submission: Submission::record(&context, |_, _| {})?,
                context,
            })
        }

        /// A buffer on the device with `map`'s values, as a depth buffer
        /// that another API wrote has them.
        fn on_device(&self, map: &DepthMap) -> Result<HostBuffer, GpuError> {
            let mut values = HostBuffer::new(
                &self.context,
                size_of_val(map.values_meters()),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryPurpose::Upload,
            )?;
            values.write(0, map.values_meters().as_bytes());
            Ok(values)
        }

        /// What the depth buffer contains after one submission with `map`.
        /// The pass reads the map's values from `device` when it is given,
        /// and otherwise uploads them. With `tracked`, the pass moves the
        /// map to a frame that equals the frame that the map describes.
        fn run(
            &mut self,
            map: &DepthMap,
            device: Option<&HostBuffer>,
            tracked: bool,
        ) -> Result<Vec<f32>, GpuError> {
            self.submission.wait_for_previous()?;
            let device = device.map(|values| values.buffer);
            let Self {
                context,
                depth,
                pixels,
                submission,
            } = self;
            depth.copy = None;
            let change = if tracked {
                depth.prepare_moved(map, device, FrameLayout::Rgba8, 7, 7)?
            } else {
                depth.prepare_map(map, device)?
            };
            // SAFETY: the previous submission has finished, and `pixels`
            // outlives the submission below, which finishes inside
            // `record_and_run`.
            unsafe { depth.set_source(context.device(), pixels.buffer) };
            submission.record_and_run(|device, command_buffer| {
                depth.record_update(device, command_buffer, change);
            })?;
            Ok(depth.buffer.floats().to_vec())
        }
    }

    #[rstest]
    #[case::at_the_frames_size((48, 32), (48, 32), false)]
    #[case::resized((48, 32), (24, 16), false)]
    #[case::moved((160, 96), (160, 96), true)]
    #[case::moved_and_resized((160, 96), (64, 40), true)]
    #[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
    fn a_map_on_the_device_gives_the_depth_that_an_uploaded_map_gives(
        #[case] frame: (u32, u32),
        #[case] map: (u32, u32),
        #[case] tracked: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let frame = Dimensions::new(frame.0, frame.1)?;
        let dimensions = Dimensions::new(map.0, map.1)?;
        let map = DepthMap::new(dimensions, depths(dimensions, 0), 500.0)?;

        let uploaded = Rig::new(frame)?.run(&map, None, tracked)?;
        let mut rig = Rig::new(frame)?;
        let values = rig.on_device(&map)?;
        let read = rig.run(&map, Some(&values), tracked)?;

        assert_eq!(
            (read.len(), read == uploaded, uploaded.contains(&0.0)),
            (frame.pixel_count(), true, false)
        );
        Ok(())
    }

    /// One pass reads maps on the device and in host memory in turn, as
    /// they are and moved, so every step has to point the resampler and the
    /// motion pass at the right buffer again.
    #[rstest]
    #[case::resized((160, 96), (64, 40))]
    #[case::at_the_frames_size((160, 96), (160, 96))]
    #[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
    fn a_pass_reads_each_map_from_where_its_values_are(
        #[case] frame: (u32, u32),
        #[case] map: (u32, u32),
    ) -> Result<(), Box<dyn std::error::Error>> {
        let frame = Dimensions::new(frame.0, frame.1)?;
        let dimensions = Dimensions::new(map.0, map.1)?;
        let maps = [
            DepthMap::new(dimensions, depths(dimensions, 0), 500.0)?,
            DepthMap::new(dimensions, depths(dimensions, 40), 500.0)?,
        ];
        // Each step: which map, whether it is on the device, and whether
        // the pass moves it.
        let steps = [
            (0, true, false),
            (0, true, true),
            (1, false, true),
            (1, true, false),
            (0, false, false),
            (1, true, true),
            (0, true, true),
        ];

        let mut rig = Rig::new(frame)?;
        let on_device = [rig.on_device(&maps[0])?, rig.on_device(&maps[1])?];
        let mut wrong = Vec::new();
        for (step, (map, device, tracked)) in steps.into_iter().enumerate() {
            let read = rig.run(&maps[map], device.then_some(&on_device[map]), tracked)?;
            let expected = Rig::new(frame)?.run(&maps[map], None, tracked)?;
            if read != expected {
                wrong.push(step);
            }
        }

        assert_eq!(wrong, Vec::<usize>::new());
        Ok(())
    }
}
