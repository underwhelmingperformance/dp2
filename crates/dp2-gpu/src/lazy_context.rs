// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, OnceLock};

use tracing::info;

use crate::GpuContext;

/// A [`GpuContext`] that opens on first use and remembers whether it could.
///
/// Opening Vulkan before ONNX Runtime has loaded made loading ONNX Runtime
/// fail on the RADV test machine, so the effects open the device when they
/// first see a frame with depth, which needs a loaded model.
pub struct LazyGpuContext {
    context: OnceLock<Option<Arc<GpuContext>>>,
    require_hardware: bool,
}

impl LazyGpuContext {
    /// A context that opens on first use. With `require_hardware`, a CPU
    /// implementation such as lavapipe counts as no device, so the effects
    /// use their CPU implementations instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::LazyGpuContext;
    ///
    /// let _context = LazyGpuContext::new(true);
    /// ```
    #[must_use]
    pub const fn new(require_hardware: bool) -> Self {
        Self {
            context: OnceLock::new(),
            require_hardware,
        }
    }

    /// The context, opening it on the first call. Returns `None` when Vulkan
    /// is unavailable or, with `require_hardware`, when the device is not a
    /// GPU.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::LazyGpuContext;
    ///
    /// let context = LazyGpuContext::new(false);
    /// assert!(context.get().is_some());
    /// ```
    pub fn get(&self) -> Option<&Arc<GpuContext>> {
        self.context
            .get_or_init(|| match GpuContext::new() {
                Ok(context) if context.is_hardware() || !self.require_hardware => {
                    info!(device = context.device_name(), "applying effects on the GPU");
                    Some(context)
                }
                Ok(context) => {
                    info!(
                        device = context.device_name(),
                        "applying effects on the CPU, because the Vulkan device is not a GPU"
                    );
                    None
                }
                Err(err) => {
                    info!(error = %err, "applying effects on the CPU, because Vulkan is unavailable");
                    None
                }
            })
            .as_ref()
    }
}
