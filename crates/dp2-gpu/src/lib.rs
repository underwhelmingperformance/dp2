// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Vulkan compute passes for the dp2 frame path. A [`GpuContext`] opens one
//! compute queue, and each pass, such as the [`Preprocessor`], owns the
//! buffers, images and pipeline that it needs.

mod box_blur;
mod context;
mod depth_bounds;
#[cfg(target_os = "linux")]
mod depth_buffer;
mod depth_input;
mod depth_map;
mod depth_resample;
mod dma_buf;
mod effect_pass;
mod error;
#[cfg(target_os = "linux")]
mod exported_memory;
mod frame;
mod gpu_effect;
mod gpu_frame;
mod importer;
mod lazy_context;
#[cfg(target_os = "linux")]
mod mapped_memfd;
mod motion;
#[cfg(target_os = "linux")]
mod output_memory;
mod pass;
mod preprocess;
mod resources;
mod subject_depth;
mod thumbnail;
#[cfg(target_os = "linux")]
mod work;

pub use context::GpuContext;
#[cfg(target_os = "linux")]
pub use depth_buffer::{DepthBuffer, DepthBufferPool};
pub use depth_input::DepthInput;
pub use depth_map::DepthMapPass;
pub use effect_pass::{
    AnaglyphPass, BackgroundBlurPass, BackgroundReplacePass, ColourPopPass, ContoursPass,
    DepthOfFieldPass, FogPass, RelightPass, SplitViewPass,
};
pub use error::{GpuError, MemoryPurpose};
#[cfg(target_os = "linux")]
pub use exported_memory::ExportedMemory;
pub use frame::{Frame, FrameLayout};
pub use gpu_effect::{GpuEffect, GpuEffectOptions};
pub use gpu_frame::{GpuFrame, PassInput};
pub use importer::GpuImporter;
pub use lazy_context::{GpuPolicy, LazyGpuContext};
#[cfg(target_os = "linux")]
pub use output_memory::GpuOutputAllocator;
pub use preprocess::Preprocessor;
pub use subject_depth::SubjectDepthPass;
#[cfg(target_os = "linux")]
pub use work::GpuWork;
