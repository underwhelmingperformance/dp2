// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Vulkan compute passes for the dp2 frame path. A [`GpuContext`] opens one
//! compute queue, and each pass, such as the [`Preprocessor`], owns the
//! buffers, images and pipeline that it needs.

mod box_blur;
mod context;
mod depth_bounds;
mod depth_map;
mod dma_buf;
mod effect_pass;
mod error;
mod frame;
mod gpu_effect;
mod gpu_frame;
#[cfg(target_os = "linux")]
mod host_memory;
mod importer;
mod lazy_context;
mod pass;
mod preprocess;
mod resources;
mod subject_depth;

pub use context::GpuContext;
pub use depth_map::DepthMapPass;
pub use effect_pass::{
    AnaglyphPass, BackgroundBlurPass, BackgroundReplacePass, ColourPopPass, ContoursPass,
    DepthOfFieldPass, FogPass, RelightPass, SplitViewPass,
};
pub use error::{GpuError, MemoryPurpose};
pub use frame::{Frame, FrameLayout};
pub use gpu_effect::GpuEffect;
pub use gpu_frame::{GpuFrame, PassInput};
#[cfg(target_os = "linux")]
pub use host_memory::{GpuWork, HostMemory};
pub use importer::GpuImporter;
pub use lazy_context::{GpuPolicy, LazyGpuContext};
pub use preprocess::Preprocessor;
pub use subject_depth::SubjectDepthPass;
