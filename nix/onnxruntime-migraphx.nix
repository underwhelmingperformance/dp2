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
  rocmVersion = "10.2.0";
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
  core = sdkWheel "core" "0245a694c7551a317a78666f2fc518c87b40d9fb64e2d76f1f0efa165e579428";
  libraries = sdkWheel "libraries" "8b75768f43dc372e1b36dd2fbfe0f82add1d06780a08d09addf445b42366441e";
  deviceHashes = {
    gfx1151 = "ae6f022bf59f5565b3a88440dd5a7c67aed73d33fa42ac89036ebcdb8df14288";
    gfx1152 = "d2b40b1fcb29b6ba7783bb5225b2ec7beede2ad5b3e7c205061d7c370aac8c75";
  };
  device = sdkWheel "device-${gpuTarget}" deviceHashes.${gpuTarget};
  migraphx =
    fetchWheel "migraphx" "migraphx-libs"
    "migraphx_libs-2.19.0+rocm${rocmVersion}-py3-none-manylinux_2_28_x86_64.whl"
    "0d5074016bfb2e54dbef2dbaa8992ae3448c769e734fa9fdfda588ae2faa3623";
  version = "1.0.0";
  plugin =
    fetchWheel "onnxruntime" "onnxruntime-ep-migraphx"
    "onnxruntime_ep_migraphx-${version}+rocm${rocmVersion}-cp312-cp312-manylinux_2_28_x86_64.whl"
    "edc4538cae7a669ab4ef9e7e8a3e122edfc7da27bf35f50069f5b341083a8099";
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
        '_rocm_sdk_core/lib/llvm/lib/libomp.so*' \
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
        '_rocm_sdk_libraries/lib/librocroller.so.*' \
        '_rocm_sdk_libraries/lib/libtensilelite-host.so.*'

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
      inherit pluginPath rocmVersion;
    };

    meta = {
      description = "AMD MIGraphX execution provider plugin for ONNX Runtime";
      homepage = "https://github.com/onnxruntime/onnxruntime-ep-amdgpu";
      license = lib.licenses.mit;
      platforms = ["x86_64-linux"];
    };
  }
