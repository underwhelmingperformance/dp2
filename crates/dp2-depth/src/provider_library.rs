// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Path, PathBuf};

use dp2_core::{ExecutionProvider, PciAddress};

/// File names of the execution provider plugins that dp2 looks for in the
/// directory of the ONNX Runtime library. ONNX Runtime keeps its own
/// provider libraries there. The WebGPU plugin's Linux wheel gives its
/// library a `lib` prefix, and ONNX Runtime's documentation does not.
const KNOWN_PLUGINS: &[&str] = &[
    "libonnxruntime_providers_webgpu.so",
    "onnxruntime_providers_webgpu.so",
    "libonnxruntime_providers_webgpu.dylib",
];

const MIGRAPHX_REGISTRATION: &str = "migraphx-ep";

/// A shared library of execution providers, which ONNX Runtime 1.23 and
/// later load at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProviderLibrary {
    /// The name to register the library under.
    pub(crate) name: String,
    pub(crate) path: PathBuf,
}

/// The plugin libraries to register: each of `configured`, then each known
/// plugin that `exists` finds next to `ort_library`. A path appears once.
pub(crate) fn provider_libraries(
    configured: &[PathBuf],
    ort_library: &Path,
    exists: impl Fn(&Path) -> bool,
) -> Vec<ProviderLibrary> {
    let found = ort_library
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty())
        .into_iter()
        .flat_map(|directory| KNOWN_PLUGINS.iter().map(move |name| directory.join(name)))
        .filter(|path| exists(path));
    let mut libraries: Vec<ProviderLibrary> = Vec::new();
    for candidate in configured.iter().cloned().chain(found) {
        let (name, path) = split_registration(&candidate);
        if libraries.iter().any(|library| library.path == path) {
            continue;
        }
        libraries.push(ProviderLibrary {
            name: name.map_or_else(|| registration_name(path), str::to_owned),
            path: path.to_path_buf(),
        });
    }
    libraries
}

pub(crate) fn split_registration(path: &Path) -> (Option<&str>, &Path) {
    if let Some((MIGRAPHX_REGISTRATION, library)) =
        path.to_str().and_then(|value| value.split_once('='))
        && !library.is_empty()
    {
        return (Some(MIGRAPHX_REGISTRATION), Path::new(library));
    }

    (None, path)
}

/// The library's file name without its `lib` prefix and its extension.
fn registration_name(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map_or_default(|stem| stem.to_string_lossy().into_owned());
    stem.strip_prefix("lib").map(str::to_owned).unwrap_or(stem)
}

/// The execution provider that a plugin device belongs to, from the name
/// that the plugin reports. dp2 skips providers that it does not know.
pub(crate) fn plugin_provider(ep_name: &str) -> Option<ExecutionProvider> {
    match ep_name {
        "WebGpuExecutionProvider" => Some(ExecutionProvider::WebGpu),
        "CUDAExecutionProvider" => Some(ExecutionProvider::Cuda),
        // AMD's factory reports the registration string as its EP identifier.
        "MIGraphXExecutionProvider" | MIGRAPHX_REGISTRATION => Some(ExecutionProvider::Migraphx),
        "OpenVINOExecutionProvider" => Some(ExecutionProvider::OpenVino),
        "CoreMLExecutionProvider" => Some(ExecutionProvider::CoreMl),
        _ => None,
    }
}

/// The directory where `provider` keeps the models that it compiles, below
/// `compiled_model_dir`. `MIGraphX` compiles a model before its first run,
/// which takes minutes, and keeps the compiled program only when it has a
/// cache directory.
pub(crate) fn compiled_model_cache(
    provider: ExecutionProvider,
    compiled_model_dir: Option<&Path>,
) -> Option<PathBuf> {
    match provider {
        ExecutionProvider::Migraphx => {
            compiled_model_dir.map(|directory| directory.join("migraphx"))
        }
        _ => None,
    }
}

/// The options for a plugin's device. `ort` passes on only the options whose
/// keys start with the device's provider name, `ep_name`, and a dot.
pub(crate) fn plugin_options(
    provider: ExecutionProvider,
    ep_name: &str,
    compiled_model_dir: Option<&Path>,
) -> Vec<(String, String)> {
    compiled_model_cache(provider, compiled_model_dir).map_or_else(Vec::new, |cache| {
        vec![(
            format!("{ep_name}.cache_dir"),
            cache.to_string_lossy().into_owned(),
        )]
    })
}

/// Chooses among a provider's GPU devices, given the PCI address that each
/// one reports, so that inference runs on the GPU that dp2-gpu opened at
/// `vulkan`. A device without an address can be chosen only when it is the
/// only one. When dp2-gpu has no GPU or cannot tell its address, the first
/// device is chosen.
pub(crate) fn choose_device(
    candidates: &[Option<PciAddress>],
    vulkan: Option<PciAddress>,
) -> Option<usize> {
    let Some(vulkan) = vulkan else {
        return (!candidates.is_empty()).then_some(0);
    };
    if let Some(index) = candidates
        .iter()
        .position(|&address| address == Some(vulkan))
    {
        return Some(index);
    }
    matches!(candidates, [None]).then_some(0)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use dp2_core::{ExecutionProvider, PciAddress};
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{
        ProviderLibrary, choose_device, plugin_options, plugin_provider, provider_libraries,
    };

    fn library(name: &str, path: &str) -> ProviderLibrary {
        ProviderLibrary {
            name: name.into(),
            path: PathBuf::from(path),
        }
    }

    #[rstest]
    #[case::configured_then_found(
        &["/opt/ep/libvendor_ep.so"],
        "/usr/lib/libonnxruntime.so",
        &["/usr/lib/libonnxruntime_providers_webgpu.so"],
        vec![
            library("vendor_ep", "/opt/ep/libvendor_ep.so"),
            library("onnxruntime_providers_webgpu", "/usr/lib/libonnxruntime_providers_webgpu.so"),
        ]
    )]
    #[case::configured_plugin_appears_once(
        &["/usr/lib/libonnxruntime_providers_webgpu.so"],
        "/usr/lib/libonnxruntime.so",
        &["/usr/lib/libonnxruntime_providers_webgpu.so"],
        vec![library("onnxruntime_providers_webgpu", "/usr/lib/libonnxruntime_providers_webgpu.so")]
    )]
    #[case::migraphx_registration_with_a_renamed_library(
        &["migraphx-ep=/opt/ep/libdp2-amd.so"],
        "/usr/lib/libonnxruntime.so",
        &[],
        vec![library("migraphx-ep", "/opt/ep/libdp2-amd.so")]
    )]
    #[case::nothing_next_to_onnx_runtime(&[], "/usr/lib/libonnxruntime.so", &[], vec![])]
    #[case::onnx_runtime_found_by_the_linker(
        &[],
        "libonnxruntime.so",
        &["libonnxruntime_providers_webgpu.so"],
        vec![]
    )]
    fn libraries_come_from_the_configuration_and_from_next_to_onnx_runtime(
        #[case] configured: &[&str],
        #[case] ort_library: &str,
        #[case] present: &[&str],
        #[case] expected: Vec<ProviderLibrary>,
    ) {
        let configured: Vec<PathBuf> = configured.iter().map(PathBuf::from).collect();

        let libraries = provider_libraries(&configured, Path::new(ort_library), |path| {
            present.iter().any(|present| Path::new(present) == path)
        });

        assert_eq!(libraries, expected);
    }

    #[rstest]
    #[case("WebGpuExecutionProvider", Some(ExecutionProvider::WebGpu))]
    #[case("CUDAExecutionProvider", Some(ExecutionProvider::Cuda))]
    #[case("MIGraphXExecutionProvider", Some(ExecutionProvider::Migraphx))]
    #[case::amd_plugin("migraphx-ep", Some(ExecutionProvider::Migraphx))]
    #[case("OpenVINOExecutionProvider", Some(ExecutionProvider::OpenVino))]
    #[case("CoreMLExecutionProvider", Some(ExecutionProvider::CoreMl))]
    #[case("CPUExecutionProvider", None)]
    #[case("ExampleExecutionProvider", None)]
    fn plugin_devices_map_to_known_providers(
        #[case] ep_name: &str,
        #[case] expected: Option<ExecutionProvider>,
    ) {
        assert_eq!(plugin_provider(ep_name), expected);
    }

    #[rstest]
    #[case::migraphx_with_a_directory(
        ExecutionProvider::Migraphx,
        "migraphx-ep",
        Some("/cache/dp2/compiled"),
        vec![("migraphx-ep.cache_dir".to_owned(), "/cache/dp2/compiled/migraphx".to_owned())]
    )]
    #[case::migraphx_without_a_directory(ExecutionProvider::Migraphx, "migraphx-ep", None, vec![])]
    #[case::webgpu(ExecutionProvider::WebGpu, "WebGpuExecutionProvider", Some("/cache/dp2/compiled"), vec![])]
    fn migraphx_keeps_compiled_models_in_the_cache(
        #[case] provider: ExecutionProvider,
        #[case] ep_name: &str,
        #[case] directory: Option<&str>,
        #[case] expected: Vec<(String, String)>,
    ) {
        assert_eq!(
            plugin_options(provider, ep_name, directory.map(Path::new)),
            expected
        );
    }

    const GPU: PciAddress = PciAddress {
        domain: 0,
        bus: 0xc3,
        device: 0,
        function: 0,
    };
    const OTHER_GPU: PciAddress = PciAddress {
        domain: 0,
        bus: 0x01,
        device: 0,
        function: 0,
    };

    #[rstest]
    #[case::the_matching_device(vec![Some(OTHER_GPU), Some(GPU)], Some(GPU), Some(1))]
    #[case::a_lone_device_without_an_address(vec![None], Some(GPU), Some(0))]
    #[case::only_another_gpu(vec![Some(OTHER_GPU)], Some(GPU), None)]
    #[case::several_devices_without_addresses(vec![None, None], Some(GPU), None)]
    #[case::no_vulkan_address(vec![Some(OTHER_GPU), Some(GPU)], None, Some(0))]
    #[case::no_devices(vec![], Some(GPU), None)]
    fn chooses_the_gpu_that_dp2_gpu_uses(
        #[case] candidates: Vec<Option<PciAddress>>,
        #[case] vulkan: Option<PciAddress>,
        #[case] expected: Option<usize>,
    ) {
        assert_eq!(choose_device(&candidates, vulkan), expected);
    }
}
