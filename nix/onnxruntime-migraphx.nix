# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{
  lib,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  patchelf,
  unzip,
  zlib,
  gpuTarget ? "gfx1152",
}: let
  rocmVersion = "10.1.0";
  amd = "https://stable.repo.amd.com/rocm";
  fetchWheel = component: project: wheel: sha256:
    fetchurl {
      url = "${amd}/${component}/whl-next/${project}/${lib.replaceStrings ["+"] ["%2B"] wheel}";
      name = wheel;
      inherit sha256;
    };
  sdkWheel = component: sha256:
    fetchWheel "core" "rocm-sdk-${component}"
    "rocm_sdk_${lib.replaceStrings ["-"] ["_"] component}-${rocmVersion}-py3-none-linux_x86_64.whl"
    sha256;
  core = sdkWheel "core" "a1a2433334ac61a526c6bae2f58f6bbc9b525f5a9e008e76a1a48d07f64f0703";
  libraries = sdkWheel "libraries" "ffb36d5e1d97e96c191052a10c39a1a7a4ddb4da4a88d3166ab4bf7bfdb94cf6";
  deviceHashes = {
    gfx1151 = "e4e4d9b9a5020d0b971aec956f024514ced3ba80857aad7c42ef57bee9ebba5f";
    gfx1152 = "e070fe1682572d32f60afca8220329636929a6c1d3c2638266a06be449fd20fb";
  };
  device = sdkWheel "device-${gpuTarget}" deviceHashes.${gpuTarget};
  migraphx =
    fetchWheel "migraphx" "migraphx-libs"
    "migraphx_libs-2.18.0+rocm${rocmVersion}-py3-none-manylinux_2_28_x86_64.whl"
    "0a625d0fc835db4727af8b6199a0a85bcaa0578cc2a873f6fbbe36b70d84713b";
  version = "1.0.0";
  plugin =
    fetchWheel "onnxruntime" "onnxruntime-ep-migraphx"
    "onnxruntime_ep_migraphx-${version}+rocm${rocmVersion}-cp312-cp312-manylinux_2_28_x86_64.whl"
    "f43aafe7581fc7f82f94518424c86418371cdcc31c2cb399cec14e7d5c8cd19c";
  pluginPath = "lib/onnxruntime_ep_migraphx/libdp2-migraphx.so";
in
  stdenv.mkDerivation {
    pname = "onnxruntime-migraphx-${gpuTarget}";
    inherit version;

    strictDeps = true;
    nativeBuildInputs = [autoPatchelfHook patchelf unzip];
    buildInputs = [stdenv.cc.cc.lib zlib];
    autoPatchelfFlags = ["--relativize-rpath"];
    dontStrip = true;
    dontUnpack = true;

    installPhase = ''
      runHook preInstall
      mkdir -p "$out/lib"
      cd "$out/lib"

      unzip -q ${core} \
        '_rocm_sdk_core/lib/libamd_comgr.so.*' \
        '_rocm_sdk_core/lib/libamdhip64.so.*' \
        '_rocm_sdk_core/lib/libhiprtc*.so.*' \
        '_rocm_sdk_core/lib/libhsa-runtime64.so.*' \
        '_rocm_sdk_core/lib/librocm_kpack.so.*' \
        '_rocm_sdk_core/lib/librocprofiler-register.so.*' \
        '_rocm_sdk_core/lib/libroctx64.so.*' \
        '_rocm_sdk_core/lib/llvm/amdgcn/bitcode/*' \
        '_rocm_sdk_core/lib/llvm/lib/libclang-cpp.so.*' \
        '_rocm_sdk_core/lib/llvm/lib/libLLVM.so.*' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_bz2.so' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_drm*.so.*' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_elf.so.*' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_liblzma.so.*' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_numa.so.*' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_sqlite3.so' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_z.so.*' \
        '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_zstd.so.*' \
        '_rocm_sdk_core/share/doc/*/LICENSE.*'

      unzip -q ${libraries} \
        '_rocm_sdk_libraries/lib/libMIOpen.so.*' \
        '_rocm_sdk_libraries/lib/libhipblaslt.so.*' \
        '_rocm_sdk_libraries/lib/liborigami.so.*' \
        '_rocm_sdk_libraries/lib/librocblas.so.*' \
        '_rocm_sdk_libraries/lib/librocroller.so.*'

      unzip -q ${device} \
        '_rocm_sdk_libraries/.kpack/blas_lib_${gpuTarget}.kpack' \
        '_rocm_sdk_libraries/.kpack/miopen_lib_${gpuTarget}.kpack' \
        '_rocm_sdk_libraries/lib/libMIOpenCKGroupedConv_${gpuTarget}.so' \
        '_rocm_sdk_libraries/lib/hipblaslt/library/*' \
        '_rocm_sdk_libraries/lib/rocblas/library/*' \
        ${lib.optionalString (gpuTarget == "gfx1151") "'_rocm_sdk_libraries/share/miopen/db/*'"}

      unzip -q ${migraphx} 'migraphx_libs/libmigraphx*.so.[0-9]*' -x \
        'migraphx_libs/*.hip-amdgcn-*'
      unzip -q ${migraphx} 'migraphx_libs/*.hip-amdgcn-*--${gpuTarget}'
      unzip -q ${plugin} 'onnxruntime_ep_migraphx/libmigraphx-ep.so'
      mv onnxruntime_ep_migraphx/libmigraphx-ep.so "$out/${pluginPath}"
      runHook postInstall
    '';

    # MIGraphX opens its GPU backend with dlopen, so it has no DT_NEEDED entry.
    postFixup = ''
      addAutoPatchelfSearchPath "$out/lib"
      autoPatchelf "$out"
      for library in "$out"/lib/migraphx_libs/libmigraphx.so.*; do
        patchelf --add-rpath '$ORIGIN' "$library"
      done
    '';
    dontAutoPatchelf = true;

    passthru = {
      inherit pluginPath;
    };

    meta = {
      description = "AMD MIGraphX execution provider plugin for ONNX Runtime";
      homepage = "https://github.com/onnxruntime/onnxruntime-ep-amdgpu";
      license = lib.licenses.mit;
      platforms = ["x86_64-linux"];
    };
  }
