// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ModelId;

/// An ONNX Runtime execution provider that runs a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider {
    /// The CPU.
    Cpu,
    /// NVIDIA CUDA.
    Cuda,
    /// AMD `MIGraphX`.
    Migraphx,
    /// Intel `OpenVINO`.
    #[serde(rename = "openvino")]
    OpenVino,
    /// The cross-vendor `WebGPU` provider.
    #[serde(rename = "webgpu")]
    WebGpu,
    /// Apple `CoreML`.
    #[serde(rename = "coreml")]
    CoreMl,
}

/// The kind of device that runs a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeDevice {
    /// The CPU.
    Cpu,
    /// A GPU.
    Gpu,
    /// The provider chooses the device and does not report it.
    Unknown,
}

impl ExecutionProvider {
    /// Returns the kind of device that the provider runs models on.
    ///
    /// dp2 does not set `OpenVINO`'s device type, so `OpenVINO` uses its
    /// default, the CPU. `CoreML` picks the CPU, the GPU or the Neural Engine
    /// for each part of the model.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ComputeDevice, ExecutionProvider};
    ///
    /// assert_eq!(ExecutionProvider::Cuda.device(), ComputeDevice::Gpu);
    /// assert_eq!(ExecutionProvider::OpenVino.device(), ComputeDevice::Cpu);
    /// ```
    #[must_use]
    pub const fn device(self) -> ComputeDevice {
        match self {
            Self::Cpu | Self::OpenVino => ComputeDevice::Cpu,
            Self::Cuda | Self::Migraphx | Self::WebGpu => ComputeDevice::Gpu,
            Self::CoreMl => ComputeDevice::Unknown,
        }
    }
}

impl fmt::Display for ExecutionProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
            Self::Migraphx => "MIGraphX",
            Self::OpenVino => "OpenVINO",
            Self::WebGpu => "WebGPU",
            Self::CoreMl => "CoreML",
        })
    }
}

/// The depth model that effects use, and the execution provider that runs
/// it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveModel {
    /// The model.
    pub id: ModelId,
    /// The execution provider that the model's session uses. It is `None`
    /// for a model that is selected and has not loaded yet: the provider is
    /// known once a session exists.
    pub execution_provider: Option<ExecutionProvider>,
}

impl ActiveModel {
    /// Whether the model has loaded at least once, so an estimator for it
    /// is installed.
    ///
    /// # Examples
    ///
    /// ```
    /// use dp2_core::{ActiveModel, ExecutionProvider, ModelId};
    ///
    /// let selected = ActiveModel {
    ///     id: ModelId::new("s"),
    ///     execution_provider: None,
    /// };
    /// let loaded = ActiveModel {
    ///     execution_provider: Some(ExecutionProvider::Cpu),
    ///     ..selected.clone()
    /// };
    /// assert_eq!([selected.is_loaded(), loaded.is_loaded()], [false, true]);
    /// ```
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.execution_provider.is_some()
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{ComputeDevice, ExecutionProvider};

    #[rstest]
    #[case(ExecutionProvider::Cpu, ComputeDevice::Cpu)]
    #[case(ExecutionProvider::Cuda, ComputeDevice::Gpu)]
    #[case(ExecutionProvider::Migraphx, ComputeDevice::Gpu)]
    #[case(ExecutionProvider::OpenVino, ComputeDevice::Cpu)]
    #[case(ExecutionProvider::WebGpu, ComputeDevice::Gpu)]
    #[case(ExecutionProvider::CoreMl, ComputeDevice::Unknown)]
    fn each_provider_reports_its_device(
        #[case] provider: ExecutionProvider,
        #[case] device: ComputeDevice,
    ) {
        assert_eq!(provider.device(), device);
    }
}
