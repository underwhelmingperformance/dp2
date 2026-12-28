# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{
  lib,
  fetchurl,
  fetchzip,
  llvmPackages,
  onnxruntime,
  python3,
  unzip,
}: let
  dawnVersion = "20261124.184352";
  dawnDirectory = "dawn-${dawnVersion}";
  dawnArchive = fetchurl {
    url = "https://github.com/google/dawn/archive/v${dawnVersion}.zip";
    sha256 = "753c90bef3a5239237e98e0914e098a1d20bd1f15d7546943a9f22564d1010fc";
  };

  khronosSource = repo: rev: sha256:
    fetchurl {
      url = "https://codeload.github.com/KhronosGroup/${repo}/tar.gz/${rev}";
      inherit sha256;
    };

  dawnSources = {
    "spirv-headers/src" = khronosSource "SPIRV-Headers" "fb1379425b16e58dcbdda7be0f8604a7f5cdce78" "392a1bdee677e72186fa1bebca50231bc66a3c266ea3288a8aec5f2ff61e0074";
    "spirv-tools/src" = khronosSource "SPIRV-Tools" "4a21a48a3840e6e47ded4f1951f7d301b9fc37c3" "40e2d03b7ee227f2e1920392965fe91fe7d955c17533783181af44a68163061d";
    "vulkan-headers/src" = khronosSource "Vulkan-Headers" "d277a0a3cda9c682708c93279f0c72cd6b0ae3f3" "cda011ecf44c32e281f11662933a02b42d5e1277243ebb2f1ebef8ee35876aae";
    "vulkan-utility-libraries/src" = khronosSource "Vulkan-Utility-Libraries" "92ff93e94cbf0244336720ed98cbfdc2c84d5350" "f741dcc39e6715715480dc3a6d33bda9289fc92b97d47d21fe186451deca3259";
  };

  # Microsoft's onnxruntime repository has returned 404 since November 2026.
  # AMD's ROCm/onnxruntime has the WebGPU plugin v0.6.0 commit; its compiled
  # source paths and shaders match the v0.6.0 wheel on PyPI (sha256
  # 791d991f2779ae23cdd273d4689413e798080cfa4b736012ec53da8cd14a7c79).
  # Return to Microsoft's repository if it reappears.
  ortRevision = "2b68ec0faadd6bdb0c8121f3bc16e4551e9975ff";
  onnxSource = fetchzip {
    url = "https://codeload.github.com/onnx/onnx/tar.gz/v1.23.2";
    extension = "tar.gz";
    hash = "sha256-5o8WhE8nQbDWN2gDs+HF1wrXbMqYg5/h0FrF5y1cils=";
  };
  cpuinfoSource = fetchzip {
    url = "https://codeload.github.com/pytorch/cpuinfo/tar.gz/66ee79c038d70dad9f08705b2c9b3e58f6d8f512";
    extension = "tar.gz";
    hash = "sha256-A+kTj3GthwmO2kKeG3gG/zjvvt45OmuEvAtRLzwfEyM=";
  };

  base = onnxruntime.override {
    inherit (llvmPackages) stdenv;
    pythonSupport = false;
    cudaSupport = false;
    openvinoSupport = false;
    rocmSupport = false;
  };
  python = python3.withPackages (ps: [ps.jinja2]);
in
  base.overrideAttrs (final: previous: {
    pname = "onnxruntime-webgpu";
    version = "0.6.0";
    # nixpkgs' onnxruntime (1.32.0) patches eigen, cpuinfo and onnx with
    # files referenced as ${src}/cmake/patches/..., so src must be the
    # unpacked tree rather than the tarball. The ROCm tree predates the
    # eigen patch, so supply the copy from upstream v1.32.0 at the path
    # nixpkgs expects.
    src = fetchzip {
      name = "onnxruntime-${ortRevision}";
      url = "https://codeload.github.com/ROCm/onnxruntime/tar.gz/${ortRevision}";
      extension = "tar.gz";
      hash = "sha256-/me5ZXupCQLQN2YxGX1GU4uZ2TWCKgmLy/ZWkxDQI+Q=";
      postFetch = ''
        cp ${./onnxruntime-eigen-sse2-pcmp-lt-int64-sign.patch} \
          "$out/cmake/patches/eigen/sse2-pcmp-lt-int64-sign.patch"
      '';
    };
    patches = [];
    outputs = ["out"];
    separateDebugInfo = false;
    doCheck = false;

    nativeBuildInputs = previous.nativeBuildInputs ++ [python unzip];
    postPatch = ''
      cp -r ${cpuinfoSource} cpuinfo
      chmod -R u+w cpuinfo
      patch -d cpuinfo -p1 < cmake/patches/cpuinfo/fix_missing_sysfs_fallback.patch
      patch -d cpuinfo -p1 < cmake/patches/cpuinfo/enable_deinit_refcounting.patch

      unzip -q ${dawnArchive}
      ${lib.concatStringsSep "\n" (lib.mapAttrsToList (dir: archive: ''
          mkdir -p ${dawnDirectory}/third_party/${dir}
          tar -xzf ${archive} --strip-components=1 -C ${dawnDirectory}/third_party/${dir}
        '')
        dawnSources)}
    '';
    preConfigure = ''
      cmakeFlagsArray+=(
        "-Donnxruntime_CUSTOM_DAWN_SRC_PATH=$PWD/${dawnDirectory}"
        "-DFETCHCONTENT_SOURCE_DIR_PYTORCH_CPUINFO=$PWD/cpuinfo"
      )
    '';
    cmakeFlags =
      lib.filter (flag: !(lib.hasPrefix "-DFETCHCONTENT_SOURCE_DIR_ONNX:" flag || lib.hasPrefix "-DFETCHCONTENT_SOURCE_DIR_DLPACK:" flag || lib.hasPrefix "-DFETCHCONTENT_SOURCE_DIR_PYTORCH_CPUINFO:" flag)) previous.cmakeFlags
      ++ [
        (lib.cmakeFeature "FETCHCONTENT_SOURCE_DIR_ONNX" "${onnxSource}")
        (lib.cmakeBool "onnxruntime_USE_WEBGPU" true)
        (lib.cmakeBool "onnxruntime_USE_EP_API_ADAPTERS" true)
        (lib.cmakeBool "onnxruntime_ENABLE_LTO" false)
        (lib.cmakeFeature "onnxruntime_PLUGIN_EP_VERSION" final.version)
        (lib.cmakeBool "DAWN_FETCH_DEPENDENCIES" false)
        (lib.cmakeBool "DAWN_USE_WAYLAND" false)
        (lib.cmakeFeature "DAWN_JINJA2_DIR" "")
        (lib.cmakeFeature "Python_EXECUTABLE" (lib.getExe python))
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
        changelog = "https://github.com/ROCm/onnxruntime/commit/${ortRevision}";
        platforms = lib.platforms.linux;
      };
  })
