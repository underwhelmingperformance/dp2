// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, OnceLock};

use tracing::info;

use crate::GpuContext;

/// Which Vulkan devices dp2 uses for frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuPolicy {
    /// Only a hardware GPU. A CPU implementation such as lavapipe counts as
    /// no device, because the CPU code is faster than it.
    #[default]
    Hardware,
    /// Any Vulkan device, including a CPU implementation such as lavapipe.
    Any,
    /// No device. Frames are processed on the CPU.
    Off,
}

/// A [`GpuContext`] that opens on first use and remembers whether it could.
pub struct LazyGpuContext {
    context: OnceLock<Option<Arc<GpuContext>>>,
    policy: GpuPolicy,
}

static SHARED: OnceLock<Arc<LazyGpuContext>> = OnceLock::new();
static SHARED_POLICY: OnceLock<GpuPolicy> = OnceLock::new();

impl LazyGpuContext {
    /// The process's context. The depth estimator, the importer and the
    /// effects share it, so the process opens one Vulkan device. It follows
    /// the policy from [`LazyGpuContext::set_shared_policy`], or
    /// [`GpuPolicy::Hardware`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use dp2_gpu::LazyGpuContext;
    ///
    /// assert!(Arc::ptr_eq(
    ///     &LazyGpuContext::shared(),
    ///     &LazyGpuContext::shared()
    /// ));
    /// ```
    #[must_use]
    pub fn shared() -> Arc<Self> {
        Arc::clone(
            SHARED.get_or_init(|| {
                Arc::new(Self::new(SHARED_POLICY.get().copied().unwrap_or_default()))
            }),
        )
    }

    /// Sets the policy of [`LazyGpuContext::shared`]. Returns `false`, and
    /// changes nothing, when the policy is already set or the shared context
    /// already exists.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::{GpuPolicy, LazyGpuContext};
    ///
    /// assert!(LazyGpuContext::set_shared_policy(GpuPolicy::Off));
    /// assert!(!LazyGpuContext::set_shared_policy(GpuPolicy::Any));
    /// ```
    pub fn set_shared_policy(policy: GpuPolicy) -> bool {
        SHARED.get().is_none() && SHARED_POLICY.set(policy).is_ok()
    }

    /// A context that opens on first use, following `policy`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_gpu::{GpuPolicy, LazyGpuContext};
    ///
    /// let context = LazyGpuContext::new(GpuPolicy::Off);
    /// assert!(context.get().is_none());
    /// ```
    #[must_use]
    pub const fn new(policy: GpuPolicy) -> Self {
        Self {
            context: OnceLock::new(),
            policy,
        }
    }

    /// The context, opening it on the first call. Returns `None` when Vulkan
    /// is unavailable, when the policy is [`GpuPolicy::Off`], and, with
    /// [`GpuPolicy::Hardware`], when the device is not a GPU.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use dp2_gpu::{GpuPolicy, LazyGpuContext};
    ///
    /// let context = LazyGpuContext::new(GpuPolicy::Any);
    /// assert!(context.get().is_some());
    /// ```
    pub fn get(&self) -> Option<&Arc<GpuContext>> {
        self.context
            .get_or_init(|| {
                if self.policy == GpuPolicy::Off {
                    info!("processing frames on the CPU, because the GPU is turned off");
                    return None;
                }
                match GpuContext::new() {
                    Ok(context) if context.is_hardware() || self.policy == GpuPolicy::Any => {
                        info!(device = context.device_name(), "processing frames on the GPU");
                        Some(context)
                    }
                    Ok(context) => {
                        info!(
                            device = context.device_name(),
                            "processing frames on the CPU, because the Vulkan device is not a GPU"
                        );
                        None
                    }
                    Err(err) => {
                        info!(error = %err, "processing frames on the CPU, because Vulkan is unavailable");
                        None
                    }
                }
            })
            .as_ref()
    }
}
