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
    Anaglyph3dConfig, BackdropStyle, BackgroundReplaceConfig, ColourPopConfig, ColourPopStyle,
    ContourStyle, DepthContoursConfig, DepthFogConfig, DepthRelightConfig, Dimensions,
    RelightPreset, SplitViewConfig,
};

use crate::{
    Frame, FrameLayout, GpuContext, GpuError, MemoryPurpose,
    depth_bounds::DepthBounds,
    depth_map::stop_bytes,
    pass::{Binding, DescriptorSet, Pipeline, Submission, buffer_barrier},
    resources::HostBuffer,
    subject_depth::SubjectDepths,
};

const ANAGLYPH_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/anaglyph.spv"));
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
    _pipeline: Pipeline,
    _descriptors: DescriptorSet,
    _statistics: Statistics,
    pixels: HostBuffer,
    depth: HostBuffer,
    settings: HostBuffer,
    output: HostBuffer,
    layout: FrameLayout,
    dimensions: Dimensions,
}

impl PixelEffectPass {
    fn new(
        context: &Arc<GpuContext>,
        shader: &[u8],
        statistic: Statistic,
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
        let depth = buffer(
            len * size_of::<f32>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let settings = buffer(
            settings_len,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MemoryPurpose::Upload,
        )?;
        let output = buffer(
            len * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryPurpose::Readback,
        )?;
        let statistics = Statistics::new(context, statistic, dimensions, depth.buffer)?;
        let descriptors = DescriptorSet::new(
            context,
            &[
                Binding::Storage(pixels.buffer),
                Binding::Storage(depth.buffer),
                Binding::Uniform(settings.buffer),
                Binding::Storage(output.buffer),
                Binding::Storage(statistics.result()),
            ],
        )?;
        let pipeline = Pipeline::new(context, &descriptors, shader)?;
        let groups = [
            u32::try_from(len.div_ceil(WORKGROUP)).unwrap_or(u32::MAX),
            1,
            1,
        ];
        let submission = Submission::record(context, |device, command_buffer| {
            statistics.record(device, command_buffer);
            let to_effect = [buffer_barrier(
                statistics.result(),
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
            pipeline.record_dispatch(device, command_buffer, &descriptors, groups);
            let to_host = [buffer_barrier(
                output.buffer,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::HOST_READ,
            )];
            // SAFETY: as above.
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &to_host,
                    &[],
                );
            }
        })?;
        Ok(Self {
            submission,
            _pipeline: pipeline,
            _descriptors: descriptors,
            _statistics: statistics,
            pixels,
            depth,
            settings,
            output,
            layout,
            dimensions,
        })
    }

    /// Runs the effect on `frame` and `depth` with `settings`, which start
    /// with the shader's layout flag, and returns the output frame's bytes.
    fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        settings: &[u8],
    ) -> Result<&[u8], GpuError> {
        if frame.layout() != self.layout {
            return Err(GpuError::WrongLayout {
                expected: self.layout,
                actual: frame.layout(),
            });
        }
        if frame.dimensions() != self.dimensions {
            return Err(GpuError::WrongDimensions {
                expected: self.dimensions,
                actual: frame.dimensions(),
            });
        }
        if depth.len() != self.dimensions.pixel_count() {
            return Err(GpuError::WrongDepthLength {
                expected: self.dimensions.pixel_count(),
                actual: depth.len(),
            });
        }
        self.pixels.write(0, frame.bytes());
        let depth_bytes: Vec<u8> = depth.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.depth.write(0, &depth_bytes);
        self.settings.write(0, settings);
        self.submission.run()?;
        Ok(self.output.bytes())
    }

    fn bgra(&self) -> u32 {
        u32::from(self.layout == FrameLayout::Bgra8)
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
                32,
                layout,
                dimensions,
            )?,
        })
    }

    /// Applies fog to `frame` with its depth map `depth`, in metres in
    /// row-major order, and returns the output frame's bytes in the frame's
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
    ///     pass.run(&frame, &[2.0], &DepthFogConfig::default())?.len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &DepthFogConfig,
    ) -> Result<&[u8], GpuError> {
        let [red, green, blue] = config.tint.rgb().map(f32::from);
        let mut settings = Vec::with_capacity(32);
        settings.extend_from_slice(&self.inner.bgra().to_le_bytes());
        settings.extend_from_slice(&config.density.strength().to_le_bytes());
        settings.extend_from_slice(&[0; 8]);
        for value in [red, green, blue, 0.0] {
            settings.extend_from_slice(&value.to_le_bytes());
        }
        self.inner.run(frame, depth, &settings)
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
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Applies colour pop to `frame` with its depth map `depth`, in metres
    /// in row-major order, and returns the output frame's bytes in the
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
    ///     pass.run(&frame, &[2.0], &ColourPopConfig::default())?.len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &ColourPopConfig,
    ) -> Result<&[u8], GpuError> {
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
        self.inner.run(frame, depth, &settings)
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
                48,
                layout,
                dimensions,
            )?,
        })
    }

    /// Replaces the background of `frame` with its depth map `depth`, in
    /// metres in row-major order, and returns the output frame's bytes in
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
    /// assert_eq!(pass.run(&frame, &[2.0], &config)?.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &BackgroundReplaceConfig,
    ) -> Result<&[u8], GpuError> {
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
        self.inner.run(frame, depth, &settings)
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
                160,
                layout,
                dimensions,
            )?,
        })
    }

    /// Draws the split view of `frame` and its depth map `depth`, in metres
    /// in row-major order, and returns the output frame's bytes in the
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
    /// assert_eq!(pass.run(&frame, &[2.0], &config)?.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &SplitViewConfig,
    ) -> Result<&[u8], GpuError> {
        let stop_count = u32::try_from(config.colormap.stops().len()).unwrap_or(u32::MAX);
        let words = [
            self.inner.bgra(),
            self.inner.dimensions.width(),
            stop_count,
            0,
        ];
        let mut settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        settings.extend(stop_bytes(config.colormap));
        self.inner.run(frame, depth, &settings)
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
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Relights `frame` with its depth map `depth`, in metres in row-major
    /// order, and returns the output frame's bytes in the frame's layout.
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
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &DepthRelightConfig,
    ) -> Result<&[u8], GpuError> {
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
        self.inner.run(frame, depth, &settings)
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
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Draws contours on `frame` from its depth map `depth`, in metres in
    /// row-major order, and returns the output frame's bytes in the frame's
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
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &DepthContoursConfig,
    ) -> Result<&[u8], GpuError> {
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
        self.inner.run(frame, depth, &settings)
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
                16,
                layout,
                dimensions,
            )?,
        })
    }

    /// Synthesises the anaglyph of `frame` from its depth map `depth`, in
    /// metres in row-major order, and returns the output frame's bytes in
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
    ///         .len(),
    ///     4
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn run(
        &mut self,
        frame: &Frame<'_>,
        depth: &[f32],
        config: &Anaglyph3dConfig,
    ) -> Result<&[u8], GpuError> {
        let width = self.inner.dimensions.width();
        #[expect(
            clippy::cast_precision_loss,
            reason = "frame widths are far below 2^24, as in Anaglyph3dEffect"
        )]
        let max_shift = width as f32 * config.strength.max_shift_fraction();
        let words = [self.inner.bgra(), width, max_shift.to_bits(), 0];
        let settings: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.inner.run(frame, depth, &settings)
    }
}
