// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Motion-compensated depth on the GPU, as
//! `docs/motion-compensated-depth.md` describes.

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::{Dimensions, PyramidLayout};
use zerocopy::IntoBytes;

use crate::{
    GpuContext, GpuError, MemoryPurpose,
    pass::{Binding, DescriptorSet, Pipeline},
    resources::HostBuffer,
};

const REDUCE_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/motion_reduce.spv"));
const HALVE_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/motion_halve.spv"));
const MATCH_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/motion_match.spv"));
const MEDIAN_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/motion_median.spv"));
const WARP_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/motion_warp.spv"));

/// The number of recent frames whose pyramids the pass keeps. A depth map can
/// be moved while its frame is one of them, which is about a second of frames
/// at 30 frames per second.
const SLOTS: usize = 32;

/// How far the search looks around the predicted vector on the coarsest
/// level and on the other levels, as `COARSEST_SEARCH` and `FINER_SEARCH` in
/// `dp2-core`.
const COARSEST_SEARCH: u32 = 2;
const FINER_SEARCH: u32 = 1;

/// The words of each stage's parameters. The longest set has nine.
const PARAMETER_WORDS: usize = 12;

/// The edge of the square workgroups of the stages that work on a level.
const WORKGROUP: u32 = 8;

/// The workgroup size of the warp, which works on a list of depth values.
const WARP_WORKGROUP: usize = 64;

/// Records a barrier between two compute stages of one command buffer, so
/// the second reads what the first wrote.
pub(crate) fn record_stage_barrier(device: &ash::Device, command_buffer: vk::CommandBuffer) {
    let barriers = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
    // SAFETY: the command buffer is recording.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &barriers,
            &[],
            &[],
        );
    }
}

/// One shader with its descriptor set and its parameters, which are the
/// set's last binding.
struct Stage {
    // Fields drop in this order.
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    parameters: HostBuffer,
    groups: [u32; 3],
}

impl Stage {
    fn new(
        context: &Arc<GpuContext>,
        shader: &[u8],
        buffers: &[vk::Buffer],
        groups: [u32; 3],
    ) -> Result<Self, GpuError> {
        let parameters = HostBuffer::new(
            context,
            PARAMETER_WORDS * size_of::<u32>(),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let bindings: Vec<Binding> = buffers
            .iter()
            .map(|buffer| Binding::Storage(*buffer))
            .chain([Binding::Uniform(parameters.buffer)])
            .collect();
        let descriptors = DescriptorSet::new(context, &bindings)?;
        Ok(Self {
            pipeline: Pipeline::new(context, &descriptors, shader)?,
            descriptors,
            parameters,
            groups,
        })
    }

    /// Sets the stage's parameters for the next submission. The caller has
    /// waited for the previous one.
    fn set_parameters(&mut self, words: &[u32]) {
        self.parameters.write(0, words.as_bytes());
    }

    fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        self.pipeline
            .record_dispatch(device, command_buffer, &self.descriptors, self.groups);
    }
}

/// The stages that estimate the motion on one level: the search, and the
/// median of its vectors.
struct LevelStages {
    search: Stage,
    median: Stage,
}

/// Where the parts of one pyramid level are in the pass's buffers.
#[derive(Debug, Clone, Copy)]
struct Level {
    width: u32,
    height: u32,
    /// Where the level starts in a frame's slot of the pyramids, in samples.
    samples: u32,
    /// Where the level's vectors start before and after the median, counted
    /// in vectors.
    found: u32,
    smoothed: u32,
}

impl Level {
    const fn groups(&self) -> [u32; 3] {
        [
            self.width.div_ceil(WORKGROUP),
            self.height.div_ceil(WORKGROUP),
            1,
        ]
    }
}

/// Moves depth maps to where the scene is in each frame, as `MotionField` in
/// `dp2-core` does.
///
/// The pass keeps the brightness pyramid of each recent frame. For a frame
/// and a depth map of an earlier frame, it estimates the motion between the
/// two pyramids and writes the moved depth map into a buffer that another
/// pass's shaders read.
pub(crate) struct MotionCompensator {
    // Fields drop in this order.
    reduce: Stage,
    halves: Vec<Stage>,
    /// The stages of each level, coarsest first.
    estimates: Vec<LevelStages>,
    warp: Stage,
    _pyramids: HostBuffer,
    _fields: HostBuffer,
    reference: HostBuffer,
    frame: Dimensions,
    map: Dimensions,
    bgra: bool,
    block: (u32, u32),
    /// The levels, finest first.
    levels: Vec<Level>,
    /// The number of samples of one frame's pyramid.
    slot_samples: u32,
    /// For each slot, the sequence number of the frame whose pyramid is in
    /// the slot.
    slots: [Option<u64>; SLOTS],
    next_slot: usize,
}

impl MotionCompensator {
    /// Builds the pass for RGBA or BGRA frames of `frame` dimensions and
    /// depth maps of `map` dimensions. It writes each moved map into
    /// `target`: a buffer with room for one `f32` for each value of a map.
    pub(crate) fn new(
        context: &Arc<GpuContext>,
        frame: Dimensions,
        bgra: bool,
        map: Dimensions,
        target: vk::Buffer,
    ) -> Result<Self, GpuError> {
        let layout = PyramidLayout::of(frame);
        let mut levels = Vec::with_capacity(layout.levels.len());
        let (mut samples, mut vectors) = (0, 0);
        for (width, height) in &layout.levels {
            let count = width * height;
            levels.push(Level {
                width: *width,
                height: *height,
                samples,
                found: vectors,
                smoothed: vectors + count,
            });
            samples += count;
            vectors += 2 * count;
        }
        let storage = |words: usize| {
            HostBuffer::new(
                context,
                words * size_of::<u32>(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryPurpose::Upload,
            )
        };
        let pyramids = storage(SLOTS * samples as usize)?;
        let fields = storage(2 * vectors as usize)?;
        let reference = storage(map.pixel_count())?;

        // The reduce stage reads a frame's pixels, which `set_source` binds
        // for each frame. Until then the binding refers to a buffer of the
        // pass.
        let reduce = Stage::new(
            context,
            REDUCE_SHADER,
            &[pyramids.buffer, pyramids.buffer],
            levels[0].groups(),
        )?;
        let halves = levels[1..]
            .iter()
            .map(|level| Stage::new(context, HALVE_SHADER, &[pyramids.buffer], level.groups()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut estimates = Vec::with_capacity(levels.len());
        for (index, level) in levels.iter().enumerate().rev() {
            let coarser = levels.get(index + 1);
            let mut search = Stage::new(
                context,
                MATCH_SHADER,
                &[pyramids.buffer, fields.buffer],
                level.groups(),
            )?;
            // The offsets of the two frames' levels are set for each frame.
            search.set_parameters(&Self::search_parameters(level, coarser, 0, 0));
            let mut median = Stage::new(context, MEDIAN_SHADER, &[fields.buffer], level.groups())?;
            median.set_parameters(&[level.width, level.height, level.found, level.smoothed]);
            estimates.push(LevelStages { search, median });
        }
        let mut warp = Stage::new(
            context,
            WARP_SHADER,
            &[reference.buffer, target, fields.buffer],
            [
                u32::try_from(map.pixel_count().div_ceil(WARP_WORKGROUP)).unwrap_or(u32::MAX),
                1,
                1,
            ],
        )?;
        warp.set_parameters(&[
            map.width(),
            map.height(),
            levels[0].width,
            levels[0].height,
            levels[0].smoothed,
        ]);

        Ok(Self {
            reduce,
            halves,
            estimates,
            warp,
            _pyramids: pyramids,
            _fields: fields,
            reference,
            frame,
            map,
            bgra,
            block: layout.block,
            levels,
            slot_samples: samples,
            slots: [None; SLOTS],
            next_slot: 0,
        })
    }

    /// The parameters of the search on `level`, whose levels of the current
    /// and of the reference frame start at `now` and `then` in the pyramids.
    fn search_parameters(level: &Level, coarser: Option<&Level>, now: u32, then: u32) -> [u32; 9] {
        let (coarser_width, coarser_height, coarser_field, search) =
            coarser.map_or((0, 0, 0, COARSEST_SEARCH), |coarser| {
                (
                    coarser.width,
                    coarser.height,
                    coarser.smoothed,
                    FINER_SEARCH,
                )
            });
        [
            level.width,
            level.height,
            coarser_width,
            coarser_height,
            now + level.samples,
            then + level.samples,
            coarser_field,
            level.found,
            search,
        ]
    }

    /// The dimensions of the depth maps that the pass moves.
    pub(crate) const fn map_dimensions(&self) -> Dimensions {
        self.map
    }

    /// Makes the pass move the depth map in `map`, a buffer on the GPU with
    /// a depth map of the pass's map dimensions, or the map in its own
    /// buffer for `None`.
    ///
    /// # Safety
    ///
    /// No submission that uses the pass may be pending, and `map` must be a
    /// live storage buffer of the pass's device, which lives until the
    /// submissions that read it have finished.
    pub(crate) unsafe fn read_map_from(&self, device: &ash::Device, map: Option<vk::Buffer>) {
        let map = map.unwrap_or(self.reference.buffer);
        // SAFETY: the caller guarantees that the set is idle and that the
        // buffer is live.
        unsafe { self.warp.descriptors.set_storage(device, 0, map) };
    }

    /// Uploads `values`, a depth map of the pass's map dimensions, as the
    /// map to move. The caller has waited for the submissions that read the
    /// previous map.
    pub(crate) fn write_map(&mut self, values: &[f32]) {
        self.reference.write(0, values.as_bytes());
    }

    /// Prepares the next submission to move the map from the frame with the
    /// sequence number `reference` to the frame with the sequence number
    /// `frame`. When the pass no longer has the pyramid of the reference
    /// frame, the submission leaves the map where it is. The caller has
    /// waited for the previous submission.
    pub(crate) fn prepare(&mut self, frame: u64, reference: u64) {
        let current = self.next_slot;
        self.next_slot = (current + 1) % SLOTS;
        // The newest slot with the reference frame, so a sequence number
        // that an earlier source also used refers to the later frame.
        let then = (1..SLOTS)
            .map(|age| (current + SLOTS - age) % SLOTS)
            .find(|slot| self.slots[*slot] == Some(reference))
            .unwrap_or(current);
        self.slots[current] = Some(frame);

        let offset = |slot: usize| u32::try_from(slot).unwrap_or(0) * self.slot_samples;
        let (now, then) = (offset(current), offset(then));
        self.reduce.set_parameters(&[
            self.frame.width(),
            self.frame.height(),
            self.levels[0].width,
            self.levels[0].height,
            self.block.0,
            self.block.1,
            now + self.levels[0].samples,
            u32::from(self.bgra),
        ]);
        for (halve, pair) in self.halves.iter_mut().zip(self.levels.windows(2)) {
            halve.set_parameters(&[
                pair[0].width,
                pair[0].height,
                pair[1].width,
                pair[1].height,
                now + pair[0].samples,
                now + pair[1].samples,
            ]);
        }
        let coarsest_first = self.levels.iter().enumerate().rev();
        for (stages, (index, level)) in self.estimates.iter_mut().zip(coarsest_first) {
            let coarser = self.levels.get(index + 1);
            stages
                .search
                .set_parameters(&Self::search_parameters(level, coarser, now, then));
        }
    }

    /// Points the pass at the pixels of the frame that the next submission
    /// reads.
    ///
    /// # Safety
    ///
    /// No submission that uses the pass may be pending, and `pixels` must be
    /// a live storage buffer of the pass's device with the pixels of a frame
    /// of the pass's dimensions, which lives until the next submission has
    /// finished.
    pub(crate) unsafe fn set_source(&self, device: &ash::Device, pixels: vk::Buffer) {
        // SAFETY: the caller guarantees that the set is idle and that the
        // buffer is live.
        unsafe { self.reduce.descriptors.set_storage(device, 0, pixels) };
    }

    /// Records three steps: building the frame's pyramid, estimating the
    /// motion, and moving the depth map into the target buffer. The caller
    /// adds a barrier before anything reads the target.
    pub(crate) fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        self.reduce.record(device, command_buffer);
        record_stage_barrier(device, command_buffer);
        for halve in &self.halves {
            halve.record(device, command_buffer);
            record_stage_barrier(device, command_buffer);
        }
        for stages in &self.estimates {
            stages.search.record(device, command_buffer);
            record_stage_barrier(device, command_buffer);
            stages.median.record(device, command_buffer);
            record_stage_barrier(device, command_buffer);
        }
        self.warp.record(device, command_buffer);
    }
}

#[cfg(test)]
mod tests {
    use dp2_core::{DepthMap, LumaPyramid, MotionField, PixelFormat, VideoFrame};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;
    use crate::pass::Submission;

    /// The largest difference between a moved depth and the CPU's that float
    /// rounding can explain. Vulkan allows the shader's division to be less
    /// exact than the CPU's.
    const TOLERANCE: f32 = 1e-4;

    /// An RGBA scene with deterministic detail at four scales, moved by
    /// `shift` pixels to the right and down.
    fn scene(size: Dimensions, shift: i32) -> Vec<u8> {
        let block = |x: i32, y: i32, scale: i32| {
            let cell = x
                .div_euclid(scale)
                .cast_unsigned()
                .wrapping_mul(0x9e37_79b9)
                ^ y.div_euclid(scale)
                    .cast_unsigned()
                    .wrapping_mul(0x85eb_ca6b)
                ^ scale.cast_unsigned().wrapping_mul(0x27d4_eb2f);
            (cell.wrapping_mul(0xc2b2_ae35) ^ (cell >> 15)).to_be_bytes()
        };
        (0..size.height().cast_signed())
            .flat_map(|y| (0..size.width().cast_signed()).map(move |x| (x - shift, y - shift)))
            .flat_map(|(x, y)| {
                let mut pixel = [0_u32; 3];
                for scale in [4, 8, 16, 32] {
                    for (channel, byte) in pixel.iter_mut().zip(&block(x, y, scale)[1..]) {
                        *channel += u32::from(*byte);
                    }
                }
                let [red, green, blue] = pixel.map(|sum| u8::try_from(sum / 4).unwrap_or(u8::MAX));
                [red, green, blue, 255]
            })
            .collect()
    }

    /// A depth map in which every pixel has another depth, so each value of
    /// the moved map shows which pixel it came from, with a column of
    /// infinite and a column of unusable values.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the test maps have far fewer than 2^24 pixels"
    )]
    fn depth(map: Dimensions) -> Vec<f32> {
        let width = map.width() as usize;
        (0..map.pixel_count())
            .map(|index| match index % width {
                3 => f32::INFINITY,
                5 => 0.0,
                _ => 1.0 + index as f32,
            })
            .collect()
    }

    /// The moved map after the pass has seen the scene and then the scene
    /// moved by `shift` pixels.
    fn moved_on_the_gpu(
        frame: Dimensions,
        map: Dimensions,
        shift: i32,
    ) -> Result<Vec<f32>, GpuError> {
        let context = GpuContext::new()?;
        let buffer = |bytes: usize| {
            HostBuffer::new(
                &context,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryPurpose::Upload,
            )
        };
        let mut pixels = buffer(frame.pixel_count() * 4)?;
        let target = buffer(map.pixel_count() * size_of::<f32>())?;
        let mut pass = MotionCompensator::new(&context, frame, false, map, target.buffer)?;
        pass.write_map(&depth(map));
        // SAFETY: nothing has been submitted, and `pixels` outlives the
        // submissions below, each of which finishes inside `record_and_run`.
        unsafe { pass.set_source(context.device(), pixels.buffer) };

        let mut submission = Submission::record(&context, |_, _| {})?;
        for (sequence, shift) in [(7, 0), (8, shift)] {
            pixels.write(0, &scene(frame, shift));
            pass.prepare(sequence, 7);
            submission.record_and_run(|device, command_buffer| {
                pass.record(device, command_buffer);
                record_stage_barrier(device, command_buffer);
            })?;
        }
        Ok(target.floats().to_vec())
    }

    #[rstest]
    #[case::still((160, 96), (160, 96), 0)]
    #[case::moved((160, 96), (160, 96), 5)]
    #[case::a_larger_frame_and_a_smaller_map((656, 400), (64, 40), 9)]
    #[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
    fn the_gpu_moves_a_depth_map_as_the_cpu_does(
        #[case] frame: (u32, u32),
        #[case] map: (u32, u32),
        #[case] shift: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let frame = Dimensions::new(frame.0, frame.1)?;
        let map = Dimensions::new(map.0, map.1)?;
        let pyramid = |shift| {
            VideoFrame::packed(frame, PixelFormat::Rgba8, 0, 0, scene(frame, shift))
                .and_then(|frame| LumaPyramid::new(&frame))
        };
        let field = MotionField::between(&pyramid(shift)?, &pyramid(0)?)
            .ok_or("the pyramids have different sizes")?;
        let expected = field.warp(&DepthMap::new(map, depth(map), 500.0)?);

        let moved = moved_on_the_gpu(frame, map, shift)?;

        let far_off: Vec<(usize, f32, f32)> = expected
            .values_meters()
            .iter()
            .zip(&moved)
            .enumerate()
            .filter(|(_, (cpu, gpu))| {
                cpu.to_bits() != gpu.to_bits() && (*cpu - *gpu).abs() > TOLERANCE
            })
            .map(|(index, (cpu, gpu))| (index, *cpu, *gpu))
            .collect();
        assert_eq!((moved.len(), far_off), (map.pixel_count(), Vec::new()));
        // The comparison above would also pass if neither side moved
        // anything.
        assert_eq!(expected.values_meters() == depth(map), shift == 0);
        Ok(())
    }
}
