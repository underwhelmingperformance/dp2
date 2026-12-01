// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

use ash::vk;
use dp2_core::{CaptureFormat, Dimensions};

use crate::FrameLayout;

/// What a buffer or image is for, in errors about device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPurpose {
    /// Memory that the CPU writes frames into for the GPU to read.
    Upload,
    /// Memory for an image that only the GPU reads.
    Image,
    /// Memory that the GPU writes results into for the CPU to read.
    Readback,
    /// Memory that imports a DMA-BUF.
    DmaBuf,
    /// Memory that is exported as a DMA-BUF.
    DmaBufExport,
}

impl fmt::Display for MemoryPurpose {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Upload => "uploads",
            Self::Image => "images",
            Self::Readback => "readback",
            Self::DmaBuf => "DMA-BUF imports",
            Self::DmaBufExport => "DMA-BUF exports",
        })
    }
}

/// Why a GPU pass could not be set up or run.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// The Vulkan loader library could not be loaded.
    #[error("could not load the Vulkan library")]
    Loader(#[from] ash::LoadingError),
    /// A Vulkan call returned an error.
    #[error("a Vulkan call failed: {0}")]
    Vulkan(#[from] vk::Result),
    /// No Vulkan device has a queue that runs compute shaders.
    #[error("no Vulkan device can run compute shaders")]
    NoComputeDevice,
    /// The device cannot export a storage buffer's memory as a DMA-BUF.
    #[error("the Vulkan device cannot export memory as a DMA-BUF")]
    NoDmaBufExport,
    /// The device cannot export fences as `sync_file`s with
    /// `VK_KHR_external_fence_fd`.
    #[error("the Vulkan device cannot export fences")]
    NoFenceExport,
    /// An output buffer has a write in flight.
    #[error("the output buffer already has a GPU write in flight")]
    OutputWriteInFlight,
    /// The device has no memory type that suits `purpose`.
    #[error("the Vulkan device has no memory type for {purpose}")]
    NoMemoryType {
        /// What the memory was for.
        purpose: MemoryPurpose,
    },
    /// An NV12 frame has fewer bytes than its dimensions need.
    #[error("the NV12 frame has {actual} bytes but needs {required}")]
    FrameTooSmall {
        /// The number of bytes in the frame.
        actual: usize,
        /// The number of bytes that the dimensions need.
        required: usize,
    },
    /// A frame's dimensions differ from the ones that a pass was built for.
    #[error(
        "the frame is {}x{} but the pass expects {}x{}",
        actual.width(),
        actual.height(),
        expected.width(),
        expected.height()
    )]
    WrongDimensions {
        /// The dimensions that the pass was built for.
        expected: Dimensions,
        /// The frame's dimensions.
        actual: Dimensions,
    },
    /// A frame's layout differs from the one that a pass was built for.
    #[error("the frame is laid out as {actual:?} but the pass expects {expected:?}")]
    WrongLayout {
        /// The layout that the pass was built for.
        expected: FrameLayout,
        /// The frame's layout.
        actual: FrameLayout,
    },
    /// A pass cannot read frames laid out as the frame is.
    #[error("the pass cannot read frames laid out as {0:?}")]
    UnsupportedLayout(FrameLayout),
    /// The importer's shader cannot convert buffers of a capture format,
    /// such as a compressed format.
    #[error("the GPU cannot convert {0} buffers")]
    UnsupportedCapture(CaptureFormat),
    /// A depth map has a different number of values than a pass was built
    /// for.
    #[error("the depth map has {actual} values but the pass expects {expected}")]
    WrongDepthLength {
        /// The number of values that the pass was built for.
        expected: usize,
        /// The number of values in the depth map.
        actual: usize,
    },
    /// A frame on the GPU belongs to a different Vulkan device from the
    /// pass's.
    #[error("the frame belongs to a different Vulkan device")]
    OtherDevice,
    /// A pass was asked to run a different effect from the one that it was
    /// built for.
    #[error("the GPU pass was built for a different effect")]
    PassMismatch,
    /// A frame's bytes could not form a frame.
    #[error("the GPU output could not form a frame")]
    Frame(#[from] dp2_core::FrameError),
    /// The device cannot import DMA-BUFs.
    #[error("the Vulkan device cannot import DMA-BUFs")]
    NoDmaBufImport,
    /// A system call on a DMA-BUF failed.
    #[error("a system call on a DMA-BUF failed")]
    System(#[from] rustix::io::Errno),
    /// A DMA-BUF's file descriptor could not be duplicated.
    #[error("could not duplicate a DMA-BUF's file descriptor")]
    Duplicate(#[from] std::io::Error),
    /// A memfd could not be mapped.
    #[error("could not map a memfd")]
    Map(#[source] std::io::Error),
    /// The compiled shader is not a whole number of SPIR-V words.
    #[error("the compiled shader is not valid SPIR-V")]
    Shader(#[source] std::io::Error),
}
