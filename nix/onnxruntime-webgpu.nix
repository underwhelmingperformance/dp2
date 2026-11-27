# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{
  lib,
  fetchNpmDeps,
  fetchurl,
  llvmPackages,
  nodejs,
  npmHooks,
  onnxruntime,
  python3,
  unzip,
}: let
  dawnRevision = "ec7b457e5bb1fcec6f59733c4f3dd84d2f885a38";
  dawnDirectory = "dawn-${dawnRevision}";
  dawnArchive = fetchurl {
    url = "https://github.com/google/dawn/archive/${dawnRevision}.zip";
    sha256 = "4046fc60d9956fd9621ae6ce9148fb81a36b9b54e69952e735c4315909dc56dd";
  };

  khronosSource = repo: rev: sha256:
    fetchurl {
      url = "https://codeload.github.com/KhronosGroup/${repo}/tar.gz/${rev}";
      inherit sha256;
    };

  dawnSources = {
    "spirv-headers/src" = khronosSource "SPIRV-Headers" "f31ca173eff866369e54d35e53375fadbabd58f4" "cc3295d4ae59dbfae95467d7d6b3f57341f4a666dfe1013aaa612aa06a3a99ca";
    "spirv-tools/src" = khronosSource "SPIRV-Tools" "cb38b2342beedde25bcff582dc3528a135cf6e67" "5be6155c6abf8ddcb8690febb1216d4965552537901ff5e8e82900671f85e9f7";
    "vulkan-headers/src" = khronosSource "Vulkan-Headers" "49f1a381e2aec33ef32adf4a377b5a39ec016ec4" "6d7f8b67ba8f1e48dc8a9761510542eae8e1cd1f4918096ec283800b25fe2f90";
    "vulkan-utility-libraries/src" = khronosSource "Vulkan-Utility-Libraries" "50af38b6cd43afb1462f9ad26b8d015382d11a3d" "60de15db0010b84396771980f61457279e3f6b25d2ab05260613268424606315";
  };

  base = onnxruntime.override {
    inherit (llvmPackages) stdenv;
    pythonSupport = false;
    cudaSupport = false;
    openvinoSupport = false;
    rocmSupport = false;
  };
  wgslTemplates = "onnxruntime/core/providers/webgpu/wgsl_templates";
  python = python3.withPackages (ps: [ps.jinja2]);
in
  base.overrideAttrs (previous: {
    pname = "onnxruntime-webgpu";
    outputs = ["out"];
    separateDebugInfo = false;
    doCheck = false;

    nativeBuildInputs = previous.nativeBuildInputs ++ [nodejs npmHooks.npmConfigHook python unzip];
    npmRoot = wgslTemplates;
    npmDeps = fetchNpmDeps {
      inherit (base) src;
      sourceRoot = "source/${wgslTemplates}";
      hash = "sha256-RSKKIB3cW5dzmKURT356dPH2jQvUnwUBXU3j9BApcBQ=";
    };
    postPatch =
      previous.postPatch
      + ''
        unzip -q ${dawnArchive}
        ${lib.concatStringsSep "\n" (lib.mapAttrsToList (dir: archive: ''
            mkdir -p ${dawnDirectory}/third_party/${dir}
            tar -xzf ${archive} --strip-components=1 -C ${dawnDirectory}/third_party/${dir}
          '')
          dawnSources)}
      '';
    # A second npm ci would replace the shebangs patched by npmConfigHook.
    preConfigure = ''
      touch "${wgslTemplates}/node_modules/.install_complete"
      cmakeFlagsArray+=("-Donnxruntime_CUSTOM_DAWN_SRC_PATH=$PWD/${dawnDirectory}")
    '';
    cmakeFlags =
      previous.cmakeFlags
      ++ [
        (lib.cmakeBool "onnxruntime_USE_WEBGPU" true)
        (lib.cmakeBool "onnxruntime_USE_EP_API_ADAPTERS" true)
        (lib.cmakeBool "onnxruntime_ENABLE_LTO" false)
        (lib.cmakeFeature "onnxruntime_WGSL_TEMPLATE" "static")
        (lib.cmakeBool "DAWN_USE_WAYLAND" false)
        (lib.cmakeFeature "DAWN_JINJA2_DIR" "")
        (lib.cmakeFeature "Python3_EXECUTABLE" (lib.getExe python))
      ];

    buildPhase = ''
      runHook preBuild
      cmake --build . --target onnxruntime_providers_webgpu --parallel "$NIX_BUILD_CORES"
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 libonnxruntime_providers_webgpu.so "$out/lib/libonnxruntime_providers_webgpu.so"
      runHook postInstall
    '';
    postInstall = "";

    passthru = {
      pluginPath = "lib/libonnxruntime_providers_webgpu.so";
    };

    meta =
      previous.meta
      // {
        description = "ONNX Runtime WebGPU execution provider plugin";
        platforms = lib.platforms.linux;
      };
  })
