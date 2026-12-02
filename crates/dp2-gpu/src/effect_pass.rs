// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#![expect(
    unsafe_code,
    reason = "ash exposes every Vulkan call as unsafe; each block states what it relies on"
)]

use std::sync::Arc;

use ash::vk;
use dp2_core::{
    Anaglyph3dConfig, BackdropStyle, BackgroundBlurConfig, BackgroundReplaceConfig,
    ColourPopConfig, ColourPopStyle, ContourStyle, DepthContoursConfig, DepthFogConfig,
    DepthOfFieldConfig, DepthRelightConfig, Dimensions, RelightPreset, SplitViewConfig,
};

use crate::{
    DepthInput, FrameLayout, GpuContext, GpuError, GpuFrame, MemoryPurpose, PassInput,
    box_blur::BoxBlur,
    depth_bounds::DepthBounds,
    depth_input::{DepthChange, FrameDepth},
    depth_map::stop_bytes,
    gpu_frame::{FRAME_READERS, FramePool, frame_barrier},
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::HostBuffer,
    subject_depth::SubjectDepths,
    thumbnail::Thumbnailer,
};

const ANAGLYPH_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/anaglyph.spv"));
const BACKGROUND_BLUR_SHADER: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/background_blur.spv"));
const DEPTH_OF_FIELD_SHADER: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/depth_of_field.spv"));
const BACKGROUND_REPLACE_SHADER: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/background_replace.spv"));
const COLOUR_POP_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/colour_pop.spv"));
const CONTOURS_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_contours.spv"));
const RELIGHT_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_relight.spv"));
const SPLIT_VIEW_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/split_view.spv"));
const FOG_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/depth_fog.spv"));
const WORKGROUP: usize = 64;

/// What an effect needs to know about the whole depth map before its shader
/// runs.
#[derive(Debug, Clone, Copy)]
enum Statistic {
    /// The subject and background depths.
    SubjectDepths,
    /// The nearest and farthest usable depths.
    DepthBounds,
}

/// The component that finds an effect's [`Statistic`].
enum Statistics {
    SubjectDepths(Box<SubjectDepths>),
    DepthBounds(DepthBounds),
}

impl Statistics {
    fn new(
        context: &Arc<GpuContext>,
        statistic: Statistic,
        dimensions: Dimensions,
        depth: vk::Buffer,
    ) -> Result<Self, GpuError> {
        Ok(match statistic {
            Statistic::SubjectDepths => {
                Self::SubjectDepths(Box::new(SubjectDepths::new(context, dimensions, depth)?))
            }
            Statistic::DepthBounds => {
                Self::DepthBounds(DepthBounds::new(context, dimensions, depth)?)
            }
        })
    }

    const fn result(&self) -> vk::Buffer {
        match self {
            Self::SubjectDepths(depths) => depths.result(),
            Self::DepthBounds(bounds) => bounds.result(),
        }
    }

    fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        match self {
            Self::SubjectDepths(depths) => depths.record(device, command_buffer),
            Self::DepthBounds(bounds) => bounds.record(device, command_buffer),
        }
    }
}

/// A per-pixel effect on the GPU: one shader that reads a frame's pixels,
/// its depth map, the effect's settings and a [`Statistic`] of the depth
/// map, and writes each output pixel.
struct PixelEffectPass {
    // Fields drop in this order, and dropping the submission waits for the
    // GPU.
    submission: Submission,
    pipeline: Pipeline,
    descriptors: DescriptorSet,
    statistics: Statistics,
    blurs: Vec<BoxBlur>,
    thumbnailer: Option<Thumbnailer>,
    /// Whether the pass makes a preview thumbnail of each output frame.
    thumbnails: bool,
    pixels: HostBuffer,
    depth: FrameDepth,
    settings: HostBuffer,
    frames: FramePool,
    context: Arc<GpuContext>,
    layout: FrameLayout,
    dimensions: Dimensions,
    groups: [u32; 3],
}

impl PixelEffectPass {
    fn new(
        context: &Arc<GpuContext>,
        shader: &[u8],
        statistic: Statistic,
        blur_count: usize,
        settings_len: usize,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        if layout == FrameLayout::Nv12 {
            return Err(GpuError::UnsupportedLayout(layout));
        }
        let len = dimensions.pixel_count();
        let buffer = |size, usage, purpose| HostBuffer::new(context, size, usage, purpose);
        let pixels = buffer(
            len * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let depth = FrameDepth::new(context, dimensions, Some(layout))?;
        let settings = buffer(
            settings_len,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let frames = FramePool::new(context, dimensions);
        let output = frames.take()?;
        let statistics = Statistics::new(context, statistic, dimensions, depth.buffer())?;
        let blurs = (0..blur_count)
            .map(|_| BoxBlur::new(context, dimensions, pixels.buffer))
            .collect::<Result<Vec<_>, _>>()?;
        let mut bindings = vec![
            Binding::Storage(pixels.buffer),
            Binding::Storage(depth.buffer()),
            Binding::Uniform(settings.buffer),
            Binding::Storage(output.buffer()),
            Binding::Storage(statistics.result()),
        ];
        bindings.extend(blurs.iter().map(|blur| Binding::Storage(blur.output())));
        let descriptors = DescriptorSet::new(context, &bindings)?;
        let pipeline = Pipeline::new(context, &descriptors, shader)?;
        let thumbnailer = Thumbnailer::new(context, dimensions, output.buffer())?;
        let groups = [
            u32::try_from(len.div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
            1,
            1,
        ];
        Ok(Self {
            submission: Submission::record(context, |_, _| {})?,
            pipeline,
            descriptors,
            statistics,
            blurs,
            thumbnailer,
            thumbnails: true,
            pixels,
            depth,
            settings,
            frames,
            context: Arc::clone(context),
            layout,
            dimensions,
            groups,
        })
    }

    /// Runs the effect on `input` and `depth` with `settings`, which start
    /// with the shader's layout flag, and returns the output frame.
    fn run(
        &mut self,
        input: PassInput<'_>,
        depth: DepthInput<'_>,
        settings: &[u8],
    ) -> Result<GpuFrame, GpuError> {
        if input.layout() != self.layout {
            return Err(GpuError::WrongLayout {
                expected: self.layout,
                actual: input.layout(),
            });
        }
        if input.dimensions() != self.dimensions {
            return Err(GpuError::WrongDimensions {
                expected: self.dimensions,
                actual: input.dimensions(),
            });
        }
        self.submission.wait_for_previous()?;
        let source = match input {
            PassInput::Host(frame) => {
                self.pixels.write(0, frame.bytes());
                self.pixels.buffer
            }
            PassInput::Gpu(frame) if frame.is_on(&self.context) => frame.buffer(),
            PassInput::Gpu(_) => return Err(GpuError::OtherDevice),
        };
        let depth_change = self.depth.prepare(depth)?;
        self.settings.write(0, settings);
        let output = self.frames.take()?;
        let device = self.context.device();
        let thumbnails = self.thumbnails;
        // SAFETY: the previous submission has finished. The source is the
        // pass's own buffer or a frame that the caller keeps until the
        // returned frame's submission finishes, and the output buffer, which
        // the thumbnailer reads, lives until the returned frame drops.
        let thumbnail = unsafe {
            self.descriptors.set_storage(device, 0, source);
            self.descriptors.set_storage(device, 3, output.buffer());
            self.depth.set_source(device, source);
            for blur in &self.blurs {
                blur.set_source(device, source);
            }
            match self.thumbnailer.as_mut().filter(|_| thumbnails) {
                Some(thumbnailer) => Some(thumbnailer.prepare(device, output.buffer())?),
                None => None,
            }
        };
        let recording = EffectRecording {
            blurs: &self.blurs,
            depth: &self.depth,
            depth_change,
            statistics: &self.statistics,
            pipeline: &self.pipeline,
            descriptors: &self.descriptors,
            output: output.buffer(),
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
        let bgra = self.layout == FrameLayout::Bgra8;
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

    /// Sets the radius of blur `index` for the next submission.
    fn set_blur_radius(&mut self, index: usize, radius: u32) {
        if let Some(blur) = self.blurs.get_mut(index) {
            blur.set_radius(radius);
        }
    }

    fn bgra(&self) -> u32 {
        u32::from(self.layout == FrameLayout::Bgra8)
    }
}

/// A pass that can leave out the preview thumbnail of its output frames,
/// which nothing reads while no preview of the output is shown.
pub(crate) trait PreviewThumbnails {
    /// Chooses whether later frames get a thumbnail.
    fn set_thumbnails(&mut self, wanted: bool);
}

macro_rules! pixel_passes_with_thumbnails {
    ($($pass:ty),* $(,)?) => {
        $(
            impl PreviewThumbnails for $pass {
                fn set_thumbnails(&mut self, wanted: bool) {
                    self.inner.thumbnails = wanted;
                }
            }
        )*
    };
}

pixel_passes_with_thumbnails!(
    FogPass,
    ColourPopPass,
    BackgroundReplacePass,
    SplitViewPass,
    RelightPass,
    ContoursPass,
    AnaglyphPass,
    BackgroundBlurPass,
    DepthOfFieldPass,
);

/// The objects that a per-pixel effect's command buffer refers to.
struct EffectRecording<'pass> {
    blurs: &'pass [BoxBlur],
    depth: &'pass FrameDepth,
    depth_change: DepthChange,
    statistics: &'pass Statistics,
    pipeline: &'pass Pipeline,
    descriptors: &'pass DescriptorSet,
    output: vk::Buffer,
    groups: [u32; 3],
}

impl EffectRecording<'_> {
    /// Records the blurs, the resize of a new depth map of another size, the
    /// statistic and the effect, and makes the output readable by the
    /// frame's readers. The statistic depends only on the depth, so a frame
    /// that uses the same depth map as the previous one reads the result
    /// that is already in the statistic's buffer.
    fn record(&self, device: &ash::Device, command_buffer: vk::CommandBuffer) {
        for blur in self.blurs {
            blur.record(device, command_buffer);
        }
        if !self.blurs.is_empty() {
            let after_blurs = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            // SAFETY: the command buffer is recording.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &after_blurs,
                    &[],
                    &[],
                );
            }
        }
        if self.depth_change.writes_buffer() {
            self.depth
                .record_update(device, command_buffer, self.depth_change);
            let resized = [buffer_barrier(
                self.depth.buffer(),
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ,
            )];
            // SAFETY: the command buffer is recording, and the buffer lives
            // as long as the pass.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &resized,
                    &[],
                );
            }
        }
        if self.depth_change.map_changed() {
            self.statistics.record(device, command_buffer);
        }
        let to_effect = [buffer_barrier(
            self.statistics.result(),
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::SHADER_READ,
        )];
        // SAFETY: the command buffer is recording, and the buffer lives as
        // long as the pass.
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &to_effect,
                &[],
            );
        }
        self.pipeline
            .record_dispatch(device, command_buffer, self.descriptors, self.groups);
        let to_readers = [frame_barrier(self.output)];
        // SAFETY: as above.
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

/// Applies atmospheric fog on the GPU, as `DepthFogEffect` in `dp2-core`
/// does. The subject and background depths that scale the fog are found on
/// the GPU in the same submission.
pub struct FogPass {
    inner: PixelEffectPass,
}

impl FogPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{FogPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = FogPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                FOG_SHADER,
                Statistic::SubjectDepths,
                0,
                32,
                layout,
                dimensions,
            )?,
        })
    }

    /// Applies fog to `frame` with its depth map `depth`, in metres in
    /// row-major order, and returns the output frame in the frame's
    /// layout.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{DepthFogConfig, Dimensions};
    /// use dp2_gpu::{FogPass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = FogPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// assert_eq!(
    ///     pass.run(&frame, &[2.0], &DepthFogConfig::default())?
    ///         .bytes()?
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &DepthFogConfig,
    ) -> Result<GpuFrame, GpuError> {
        let [red, green, blue] = config.tint.rgb().map(f32::from);
        let mut settings = Vec::with_capacity(32);
        settings.extend_from_slice(&self.inner.bgra().to_le_bytes());
        settings.extend_from_slice(&config.density.strength().to_le_bytes());
        settings.extend_from_slice(&[0; 8]);
        for value in [red, green, blue, 0.0] {
            settings.extend_from_slice(&value.to_le_bytes());
        }
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Keeps the subject in colour and restyles the background on the GPU, as
/// `ColourPopEffect` in `dp2-core` does. Without a manual threshold, the
/// cutoff comes from the subject and background depths, which the GPU finds
/// in the same submission.
pub struct ColourPopPass {
    inner: PixelEffectPass,
}

impl ColourPopPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{ColourPopPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = ColourPopPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                COLOUR_POP_SHADER,
                Statistic::SubjectDepths,
                0,
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Applies colour pop to `frame` with its depth map `depth`, in metres
    /// in row-major order, and returns the output frame in the
    /// frame's layout. `config` must have passed the checks of
    /// `ColourPopEffect::new`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{ColourPopConfig, Dimensions};
    /// use dp2_gpu::{ColourPopPass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = ColourPopPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// assert_eq!(
    ///     pass.run(&frame, &[2.0], &ColourPopConfig::default())?
    ///         .bytes()?
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &ColourPopConfig,
    ) -> Result<GpuFrame, GpuError> {
        let style: u32 = match config.style {
            ColourPopStyle::Monochrome => 0,
            ColourPopStyle::Sepia => 1,
            ColourPopStyle::Dimmed => 2,
        };
        let mut settings = Vec::with_capacity(16);
        settings.extend_from_slice(&self.inner.bgra().to_le_bytes());
        settings.extend_from_slice(&style.to_le_bytes());
        settings.extend_from_slice(&u32::from(config.threshold_meters.is_some()).to_le_bytes());
        settings.extend_from_slice(&config.threshold_meters.unwrap_or_default().to_le_bytes());
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Replaces the background with a solid colour or a gradient on the GPU, as
/// `BackgroundReplaceEffect` in `dp2-core` does. Without a manual threshold,
/// the cutoff comes from the subject and background depths, which the GPU
/// finds in the same submission.
pub struct BackgroundReplacePass {
    inner: PixelEffectPass,
}

impl BackgroundReplacePass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{BackgroundReplacePass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(640, 480)?;
    /// let _pass = BackgroundReplacePass::new(&context, FrameLayout::Rgba8, size)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                BACKGROUND_REPLACE_SHADER,
                Statistic::SubjectDepths,
                0,
                48,
                layout,
                dimensions,
            )?,
        })
    }

    /// Replaces the background of `frame` with its depth map `depth`, in
    /// metres in row-major order, and returns the output frame in
    /// the frame's layout. `config` must have passed the checks of
    /// `BackgroundReplaceEffect::new`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{BackgroundReplaceConfig, Dimensions};
    /// use dp2_gpu::{BackgroundReplacePass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = BackgroundReplacePass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// let config = BackgroundReplaceConfig::default();
    /// assert_eq!(pass.run(&frame, &[2.0], &config)?.bytes()?.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &BackgroundReplaceConfig,
    ) -> Result<GpuFrame, GpuError> {
        let (gradient, solid) = match config.backdrop {
            BackdropStyle::Gradient => (1_u32, [0; 3]),
            BackdropStyle::Solid(rgb) => (0, rgb),
        };
        let dimensions = self.inner.dimensions;
        let words = [
            self.inner.bgra(),
            gradient,
            u32::from(config.threshold_meters.is_some()),
            config.threshold_meters.unwrap_or_default().to_bits(),
            dimensions.width(),
            dimensions.height(),
            0,
            0,
        ];
        let mut settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        for value in solid.map(f32::from).into_iter().chain([0.0]) {
            settings.extend_from_slice(&value.to_le_bytes());
        }
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Shows the original video on the left and the colour-mapped depth on the
/// right on the GPU, as `SplitViewEffect` in `dp2-core` does. The depth
/// bounds that normalise the depth are found on the GPU in the same
/// submission.
pub struct SplitViewPass {
    inner: PixelEffectPass,
}

impl SplitViewPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{FrameLayout, GpuContext, SplitViewPass};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = SplitViewPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                SPLIT_VIEW_SHADER,
                Statistic::DepthBounds,
                0,
                160,
                layout,
                dimensions,
            )?,
        })
    }

    /// Draws the split view of `frame` and its depth map `depth`, in metres
    /// in row-major order, and returns the output frame in the
    /// frame's layout.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{Colormap, Dimensions, SplitViewConfig};
    /// use dp2_gpu::{Frame, FrameLayout, GpuContext, SplitViewPass};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = SplitViewPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// let config = SplitViewConfig {
    ///     colormap: Colormap::Turbo,
    /// };
    /// assert_eq!(pass.run(&frame, &[2.0], &config)?.bytes()?.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &SplitViewConfig,
    ) -> Result<GpuFrame, GpuError> {
        let stop_count = u32::try_from(config.colormap.stops().len()).unwrap_or(u32::MAX);
        let words = [
            self.inner.bgra(),
            self.inner.dimensions.width(),
            stop_count,
            0,
        ];
        let mut settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        settings.extend(stop_bytes(config.colormap));
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Relights frames from surface normals of their depth on the GPU, as
/// `DepthRelightEffect` in `dp2-core` does. The depth bounds that normalise
/// the depth are found on the GPU in the same submission.
pub struct RelightPass {
    inner: PixelEffectPass,
}

impl RelightPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{FrameLayout, GpuContext, RelightPass};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = RelightPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                RELIGHT_SHADER,
                Statistic::DepthBounds,
                0,
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Relights `frame` with its depth map `depth`, in metres in row-major
    /// order, and returns the output frame in the frame's layout.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{DepthRelightConfig, Dimensions};
    /// use dp2_gpu::{Frame, FrameLayout, GpuContext, RelightPass};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = RelightPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// assert_eq!(
    ///     pass.run(&frame, &[2.0], &DepthRelightConfig::default())?
    ///         .bytes()?
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &DepthRelightConfig,
    ) -> Result<GpuFrame, GpuError> {
        let preset: u32 = match config.preset {
            RelightPreset::Studio => 0,
            RelightPreset::WarmRim => 1,
            RelightPreset::Neon => 2,
            RelightPreset::Noir => 3,
        };
        let dimensions = self.inner.dimensions;
        let words = [
            self.inner.bgra(),
            dimensions.width(),
            dimensions.height(),
            preset,
        ];
        let settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Draws iso-depth contours on the GPU, as `DepthContoursEffect` in
/// `dp2-core` does. The depth bounds that normalise the depth are found on
/// the GPU in the same submission.
pub struct ContoursPass {
    inner: PixelEffectPass,
}

impl ContoursPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{ContoursPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = ContoursPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                CONTOURS_SHADER,
                Statistic::DepthBounds,
                0,
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Draws contours on `frame` from its depth map `depth`, in metres in
    /// row-major order, and returns the output frame in the frame's
    /// layout.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{DepthContoursConfig, Dimensions};
    /// use dp2_gpu::{ContoursPass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = ContoursPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// assert_eq!(
    ///     pass.run(&frame, &[2.0], &DepthContoursConfig::default())?
    ///         .bytes()?
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &DepthContoursConfig,
    ) -> Result<GpuFrame, GpuError> {
        let style: u32 = match config.style {
            ContourStyle::Overlay => 0,
            ContourStyle::Lidar => 1,
            ContourStyle::Blueprint => 2,
        };
        let words = [
            self.inner.bgra(),
            style,
            config.spacing.bands().to_bits(),
            0,
        ];
        let settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Synthesises a red-cyan anaglyph from depth on the GPU, as
/// `Anaglyph3dEffect` in `dp2-core` does. The depth bounds that normalise the
/// depth are found on the GPU in the same submission.
pub struct AnaglyphPass {
    inner: PixelEffectPass,
}

impl AnaglyphPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{AnaglyphPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let _pass = AnaglyphPass::new(&context, FrameLayout::Rgba8, Dimensions::new(640, 480)?)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                ANAGLYPH_SHADER,
                Statistic::DepthBounds,
                0,
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Synthesises the anaglyph of `frame` from its depth map `depth`, in
    /// metres in row-major order, and returns the output frame in
    /// the frame's layout.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{Anaglyph3dConfig, Dimensions};
    /// use dp2_gpu::{AnaglyphPass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = AnaglyphPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// assert_eq!(
    ///     pass.run(&frame, &[2.0], &Anaglyph3dConfig::default())?
    ///         .bytes()?
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &Anaglyph3dConfig,
    ) -> Result<GpuFrame, GpuError> {
        let width = self.inner.dimensions.width();
        #[expect(
            clippy::cast_precision_loss,
            reason = "frame widths are far below 2^24, as in Anaglyph3dEffect"
        )]
        let max_shift = width as f32 * config.strength.max_shift_fraction();
        let words = [self.inner.bgra(), width, max_shift.to_bits(), 0];
        let settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// A blur radius as the shaders take it. `dp2-core` limits radii to 64.
fn radius(pixels: usize) -> u32 {
    u32::try_from(pixels).unwrap_or(u32::MAX)
}

/// Blurs the background behind a feathered depth cutoff on the GPU, as
/// `BackgroundBlurEffect` in `dp2-core` does. The blur and, without a manual
/// threshold, the subject and background depths are computed on the GPU in
/// the same submission.
pub struct BackgroundBlurPass {
    inner: PixelEffectPass,
}

impl BackgroundBlurPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{BackgroundBlurPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(640, 480)?;
    /// let _pass = BackgroundBlurPass::new(&context, FrameLayout::Rgba8, size)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                BACKGROUND_BLUR_SHADER,
                Statistic::SubjectDepths,
                1,
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Blurs the background of `frame` with its depth map `depth`, in metres
    /// in row-major order, and returns the output frame in the
    /// frame's layout. `config` must have passed the checks of
    /// `BackgroundBlurEffect::new`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{BackgroundBlurConfig, Dimensions};
    /// use dp2_gpu::{BackgroundBlurPass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = BackgroundBlurPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// let config = BackgroundBlurConfig::default();
    /// assert_eq!(pass.run(&frame, &[2.0], &config)?.bytes()?.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &BackgroundBlurConfig,
    ) -> Result<GpuFrame, GpuError> {
        self.inner.set_blur_radius(0, radius(config.blur_radius));
        let words = [
            self.inner.bgra(),
            u32::from(config.threshold_meters.is_some()),
            config.threshold_meters.unwrap_or_default().to_bits(),
            0,
        ];
        let settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.inner.run(input.into(), depth.into(), &settings)
    }
}

/// Simulates a shallow depth of field on the GPU, as `DepthOfFieldEffect` in
/// `dp2-core` does. The soft and strong blurs and the subject and background
/// depths are computed on the GPU in the same submission.
pub struct DepthOfFieldPass {
    inner: PixelEffectPass,
}

impl DepthOfFieldPass {
    /// Builds the pass for RGBA or BGRA frames of `dimensions`.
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
    /// use dp2_gpu::{DepthOfFieldPass, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(640, 480)?;
    /// let _pass = DepthOfFieldPass::new(&context, FrameLayout::Rgba8, size)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        context: &Arc<GpuContext>,
        layout: FrameLayout,
        dimensions: Dimensions,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            inner: PixelEffectPass::new(
                context,
                DEPTH_OF_FIELD_SHADER,
                Statistic::SubjectDepths,
                2,
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Applies the depth of field to `frame` with its depth map `depth`, in
    /// metres in row-major order, and returns the output frame in
    /// the frame's layout. `config` must have passed the checks of
    /// `DepthOfFieldEffect::new`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WrongLayout`], [`GpuError::WrongDimensions`] or
    /// [`GpuError::WrongDepthLength`] if the frame or the depth map does not
    /// fit the pass, and [`GpuError::Vulkan`] if the submission fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_core::{DepthOfFieldConfig, Dimensions};
    /// use dp2_gpu::{DepthOfFieldPass, Frame, FrameLayout, GpuContext};
    ///
    /// let context = GpuContext::new()?;
    /// let size = Dimensions::new(1, 1)?;
    /// let mut pass = DepthOfFieldPass::new(&context, FrameLayout::Rgba8, size)?;
    /// let frame = Frame::new(FrameLayout::Rgba8, size, &[10, 20, 30, 255])?;
    /// let config = DepthOfFieldConfig::default();
    /// assert_eq!(pass.run(&frame, &[2.0], &config)?.bytes()?.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run<'f>(
        &mut self,
        input: impl Into<PassInput<'f>>,
        depth: impl Into<DepthInput<'f>>,
        config: &DepthOfFieldConfig,
    ) -> Result<GpuFrame, GpuError> {
        self.inner
            .set_blur_radius(0, radius((config.blur_radius / 2).max(1)));
        self.inner.set_blur_radius(1, radius(config.blur_radius));
        let words = [
            self.inner.bgra(),
            u32::from(config.focus_meters.is_some()),
            config.focus_meters.unwrap_or_default().to_bits(),
            0,
        ];
        let settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.inner.run(input.into(), depth.into(), &settings)
    }
}
