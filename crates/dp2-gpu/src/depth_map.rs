// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::{Colormap, DepthMapConfig, Dimensions};

use crate::{
    DepthInput, FrameLayout, GpuContext, GpuError, GpuFrame, MemoryPurpose,
    depth_input::{DepthChange, FrameDepth},
    effect_pass::PreviewThumbnails,
    gpu_frame::{FRAME_READERS, FramePool, frame_barrier},
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::HostBuffer,
    thumbnail::Thumbnailer,
};

const BOUNDS_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_bounds.spv"));
const COLOUR_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_colour.spv"));
const WORKGROUP: u32 = 64;
/// The number of palette stops that the colour shader has room for.
const MAX_STOPS: usize = 9;
/// The size of the colour shader's `Settings` uniform in the std140 layout:
/// the stops as `vec4`s, six scalars, and padding to a multiple of 16.
const SETTINGS_LEN: usize = 176;
/// The bit pattern of `+inf`, which starts the search for the nearest depth.
const INFINITY_BITS: u32 = 0x7f80_0000;

/// Colours depth maps on the GPU as the depth-map effect in `dp2-core` does,
/// and returns frames in RGBA or BGRA.
///
/// The pass is built for one layout and one depth map size.
pub struct DepthMapPass {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    bounds_pipeline: Pipeline,
    colour_pipeline: Pipeline,
    descriptors: DescriptorSet,
    thumbnailer: Option<Thumbnailer>,
    /// Whether the pass makes a preview thumbnail of each output frame.
    thumbnails: bool,
    depth: FrameDepth,
    bounds: HostBuffer,
    settings: HostBuffer,
    frames: FramePool,
    context: Arc<GpuContext>,
    layout: FrameLayout,
    dimensions: Dimensions,
    groups: [u32; 3],
}

impl DepthMapPass {
    /// Builds the pass for depth maps of `dimensions` and frames laid out as
    /// `layout`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::UnsupportedLayout`] for NV12 frames, and
    /// [`GpuError`] if the device cannot create the buffers or pipelines.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::Dimensions;
    /// use dp2_gpu::{DepthMapPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = DepthMapPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        if layout == FrameLayout::Nv12 {
            return Err(GpuError::UnsupportedLayout(layout));
        }
        let len = dimensions.pixel_count();
        let depth = FrameDepth::new(context, dimensions, None)?;
        let bounds = HostBuffer::new(
            context,
            2 * size_of::<u32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryPurpose::Readback,
        )?;
        let settings = HostBuffer::new(
            context,
            SETTINGS_LEN,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let frames = FramePool::new(context, dimensions);
        let first = frames.take()?;
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(depth.buffer()),
                Binding::Storage(bounds.buffer),
                Binding::Uniform(settings.buffer),
                Binding::Storage(first.buffer()),
            ],
        )?;
        let bounds_pipeline = Pipeline::new(context, &descriptors, BOUNDS_SHADER)?;
        let colour_pipeline = Pipeline::new(context, &descriptors, COLOUR_SHADER)?;
        let thumbnailer = Thumbnailer::new(context, dimensions, first.buffer())?;
        let groups = [
            u32::try_from(len.div_ceil(WORKGROUP as usize)).unwrap_or(u32::MAX),
            1,
            1,
        ];
        Ok(Self {
            submission: Submission::record(context, |_, _| {})?,
            bounds_pipeline,
            colour_pipeline,
            descriptors,
            thumbnailer,
            thumbnails: true,
            depth,
            bounds,
            settings,
            frames,
            context: Arc::clone(context),
            layout,
            dimensions,
            groups,
        })
    }

    /// Colours `depth`, a depth map in metres in row-major order, as
    /// `config` describes, and returns the frame on the GPU, with an opaque
    /// alpha, in the pass's layout. A [`DepthInput::Map`] that the pass
    /// uploaded for the previous frame is not uploaded again.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongDepthLength`] if `depth` does not have one
    /// value for each pixel that the pass was built for, and
    /// [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{DepthMapConfig, Dimensions};
    /// use dp2_gpu::{DepthMapPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let mut pass = DepthMapPass::new(&context, FrameLayout::Rgba8, Dimensions::new(2, 1)?)?;
    /// let frame = pass.run(&[1.0, 2.0], &DepthMapConfig::default())?;
    /// assert_eq!(frame.bytes()?.len(), 8);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'d>(
        &mut self,
        depth: impl Into<DepthInput<'d>>,
        config: &DepthMapConfig,
    ) -> Result<GpuFrame, GpuError> {
        self.submission.wait_for_previous()?;
        let bgra = self.layout == FrameLayout::Bgra8;
        let depth_change = self.depth.prepare(depth.into())?;
        self.settings.write(0, &settings(config, bgra));
        let output = self.frames.take()?;
        let device = self.context.device();
        let thumbnails = self.thumbnails;
        // SAFETY: the previous submission has finished, and the output
        // buffer, which the thumbnailer reads, lives until the returned frame
        // drops.
        let thumbnail = unsafe {
            self.descriptors.set_storage(device, 3, output.buffer());
            match self.thumbnailer.as_mut().filter(|_| thumbnails) {
                Some(thumbnailer) => Some(thumbnailer.prepare(device, output.buffer())?),
                None => None,
            }
        };
        let recording = Recording {
            depth: &self.depth,
            depth_change,
            bounds: self.bounds.buffer,
            colours: output.buffer(),
            bounds_pipeline: &self.bounds_pipeline,
            colour_pipeline: &self.colour_pipeline,
            descriptors: &self.descriptors,
            groups: self.groups,
        };
        let thumbnailer = self.thumbnailer.as_ref();
        let fence = self
            .submission
            .record_and_submit(|device, command_buffer| {
                recording.record(device, command_buffer);
                if let (Some(thumbnailer), Some(thumbnail)) = (thumbnailer, &thumbnail) {
                    thumbnailer.record(device, command_buffer, thumbnail.buffer());
                }
            })?;
        let frame = GpuFrame::submitted(output, bgra, self.dimensions, Arc::clone(&fence));
        Ok(match (thumbnail, &self.thumbnailer) {
            (Some(thumbnail), Some(thumbnailer)) => frame.with_thumbnail(GpuFrame::submitted(
                thumbnail,
                bgra,
                thumbnailer.dimensions(),
                fence,
            )),
            _ => frame,
        })
    }
}

impl PreviewThumbnails for DepthMapPass {
    fn set_thumbnails(&mut self, wanted: bool) {
        self.thumbnails = wanted;
    }
}

/// The objects that the pass's command buffer refers to.
struct Recording<'pass> {
    depth: &'pass FrameDepth,
    depth_change: DepthChange,
    bounds: vk::Buffer,
    colours: vk::Buffer,
    bounds_pipeline: &'pass Pipeline,
    colour_pipeline: &'pass Pipeline,
    descriptors: &'pass DescriptorSet,
    groups: [u32; 3],
}

impl Recording<'_> {
    /// Resizes a new depth map of another size, finds the depth bounds, runs
    /// the colour pass, and makes the colours readable by the frame's
    /// readers. A frame that uses the same depth map as the previous one
    /// reads the bounds that are already in their buffer.
    fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let barrier = |buffer, src, dst, src_stage, dst_stage| {
            let barriers = [buffer_barrier(buffer, src, dst)];
            // SAFETY: the command buffer is recording, and the buffer lives
            // as long as the pass.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barriers,
                    &[],
                );
            }
        };
        if self.depth_change.writes_buffer() {
            self.depth
                .record_update(device, command_buffer, self.depth_change);
            barrier(
                self.depth.buffer(),
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
        }
        if self.depth_change.map_changed() {
            // SAFETY: the command buffer is recording, and the bounds buffer
            // was created with TRANSFER_DST.
            unsafe {
                device.cmd_fill_buffer(command_buffer, self.bounds, 0, 4, INFINITY_BITS);
                device.cmd_fill_buffer(command_buffer, self.bounds, 4, 4, 0);
            }
            barrier(
                self.bounds,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
            self.bounds_pipeline.record_dispatch(
                device,
                command_buffer,
                self.descriptors,
                self.groups,
            );
            barrier(
                self.bounds,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
        }
        self.colour_pipeline
            .record_dispatch(device, command_buffer, self.descriptors, self.groups);
        let to_readers = [frame_barrier(self.colours)];
        // SAFETY: the command buffer is recording, and the frame's buffer
        // lives until the frame drops.
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                FRAME_READERS,
                vk::DependencyFlags::empty(),
                &[],
                &to_readers,
                &[],
            );
        }
    }
}

/// The colour shader's `Settings` uniform for `config`, in the std140
/// layout, for BGRA output when `bgra` is true.
fn settings(config: &DepthMapConfig, bgra: bool) -> Vec<u8> {
    let stops = config.colormap.stops();
    let (has_range, inverse_min, inverse_max) = config.range.map_or((0_u32, 0.0, 0.0), |range| {
        (1, 1.0 / range.max_meters(), 1.0 / range.min_meters())
    });
    let scalars = [
        u32::try_from(stops.len()).unwrap_or(u32::MAX).to_le_bytes(),
        u32::from(config.invert).to_le_bytes(),
        has_range.to_le_bytes(),
        inverse_min.to_le_bytes(),
        inverse_max.to_le_bytes(),
        u32::from(bgra).to_le_bytes(),
    ];
    let mut bytes = stop_bytes(config.colormap);
    bytes.extend(scalars.into_iter().flatten());
    bytes.resize(SETTINGS_LEN, 0);
    bytes
}

/// The palette's stops as the shaders' `array<vec4<f32>, 9>`, with unused
/// stops as zeros.
pub(crate) fn stop_bytes(colormap: Colormap) -> Vec<u8> {
    let stops = colormap.stops();
    (0..MAX_STOPS)
        .flat_map(|index| {
            let [red, green, blue] = stops.get(index).copied().unwrap_or_default();
            [red, green, blue, 0.0]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

#[cfg(test)]
mod tests {
    use dp2_core::Colormap;
    use pretty_assertions::assert_eq;

    use super::MAX_STOPS;

    #[test]
    fn every_palette_fits_the_shader() {
        let too_long: Vec<Colormap> = Colormap::ALL
            .into_iter()
            .filter(|colormap| colormap.stops().len() > MAX_STOPS)
            .collect();

        assert_eq!(too_long, Vec::new());
    }
}
