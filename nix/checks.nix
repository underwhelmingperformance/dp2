# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{inputs, ...}: {
  perSystem = {
    config,
    pkgs,
    ...
  }: let
    inherit (config.dp2) craneLib commonArgs checkArgs checkArtifacts;
    args = checkArgs // {cargoArtifacts = checkArtifacts;};
    inherit (config.dp2) extensionSrc;
    extensionNodeModules = pkgs.importNpmLock.buildNodeModules {
      npmRoot = ../extensions + "/dp2@orangesquash.org.uk";
      inherit (pkgs) nodejs;
    };
    # The settings application's widget tests need a display, so plain
    # `cargo test` skips them.
    settingsWidgets = craneLib.cargoTest (args
      // {
        pname = "dp2-settings-widgets";
        cargoExtraArgs = "--locked --package dp2-settings";
        cargoTestExtraArgs = "-- --ignored";
        nativeCheckInputs = [pkgs.xvfb];
        env = {
          GDK_BACKEND = "x11";
          GSK_RENDERER = "cairo";
        };
        # Xvfb writes its display number to the FIFO once it accepts
        # connections, so reading the FIFO waits for the server.
        preCheck = ''
          mkfifo "$TMPDIR/display"
          Xvfb -displayfd 3 -screen 0 1280x800x24 -nolisten tcp 3>"$TMPDIR/display" &
          xvfb=$!
          read -r display <"$TMPDIR/display"
          export DISPLAY=":$display"
          export XDG_RUNTIME_DIR="$TMPDIR/runtime"
          mkdir -m 0700 "$XDG_RUNTIME_DIR"
        '';
        postCheck = ''
          kill "$xvfb"
        '';
      });
    # The GPU passes' tests need a Vulkan device. lavapipe runs Vulkan on the
    # CPU, so the check needs no GPU. The tests run under the Khronos
    # validation layer with synchronisation validation, and the layer stops
    # the test process at its first message, so any validation error or
    # warning fails the check.
    gpuPasses = craneLib.cargoTest (args
      // {
        pname = "dp2-gpu-passes";
        cargoExtraArgs = "--locked --package dp2-gpu";
        # lavapipe cannot export DMA-BUFs and the check has no VA-API device,
        # so those tests run on hardware.
        cargoTestExtraArgs = "-- --ignored --skip dma_buf_export_ --skip va_api_";
        env = {
          LD_LIBRARY_PATH = "${pkgs.vulkan-loader}/lib";
          VK_DRIVER_FILES = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.${pkgs.stdenv.hostPlatform.uname.processor}.json";
          VK_ADD_LAYER_PATH = "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
          VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation";
          VK_KHRONOS_VALIDATION_VALIDATE_SYNC = "true";
          VK_KHRONOS_VALIDATION_REPORT_FLAGS = "error,warn";
          VK_KHRONOS_VALIDATION_DEBUG_ACTION = "VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK";
        };
      });
    modelTestEnv = {
      DP2_TEST_MODEL = config.dp2.testModels.small;
      DP2_TEST_STREAMING_MODEL = config.dp2.testModels.smallStream4;
      ORT_DYLIB_PATH = "${pkgs.onnxruntime}/lib/libonnxruntime${pkgs.stdenv.hostPlatform.extensions.sharedLibrary}";
      ORT_DISABLE_TELEMETRY = "1";
    };
    # Runs Depth Pro 2 Small on ONNX Runtime's CPU provider and compares the
    # depth with recorded values.
    depthModel = craneLib.cargoTest (args
      // {
        pname = "dp2-depth-model";
        cargoExtraArgs = "--locked --package dp2-depth --test onnx_model";
        cargoTestExtraArgs = "-- --ignored --skip a_webgpu_";
        env = modelTestEnv;
      });
    # Runs the same model in a `dp2 infer` child and compares the depth with
    # the same recorded values.
    inferenceChild = craneLib.cargoTest (args
      // {
        pname = "dp2-inference-child";
        cargoExtraArgs = "--locked --package dp2 --test inference_child";
        cargoTestExtraArgs = "-- --ignored --skip a_migraphx_";
        env = modelTestEnv;
      });
    pipewireIntegration = craneLib.mkCargoDerivation (args
      // {
        pname = "dp2-pipewire-integration";
        doCheck = true;
        buildPhaseCargoCommand = ''
          cargoWithProfile test --locked -p dp2-pipewire -p dp2 \
            --test connection --test pipewire_integration --no-run
        '';
        checkPhaseCargoCommand = ''
          timeout 300 cargo test --locked -p dp2-pipewire -p dp2 \
            --test connection --test pipewire_integration -- --ignored
        '';
        nativeCheckInputs = [
          pkgs.cacert
          pkgs.pipewire
          pkgs.wireplumber
          pkgs.systemd
        ];
        env =
          modelTestEnv
          // {
            DP2_TEST_VIDEO = config.dp2.testVideo;
            GST_PLUGIN_SYSTEM_PATH_1_0 = pkgs.lib.makeSearchPath "lib/gstreamer-1.0" [
              pkgs.gst_all_1.gstreamer
              pkgs.gst_all_1.gst-plugins-base
              pkgs.gst_all_1.gst-plugins-good
            ];
          };
      });
  in {
    checks =
      {
        build = config.packages.default;

        clippy = craneLib.cargoClippy (args
          // {
            cargoClippyExtraArgs = "--all-targets -- --deny warnings";
          });

        doc = craneLib.cargoDoc (args
          // {
            cargoDocExtraArgs = "--no-deps";
            env.RUSTDOCFLAGS = "--deny warnings";
          });

        tests = craneLib.cargoTest (args
          // {
            # The model cache builds an HTTPS client, which needs the system's
            # CA certificates.
            nativeCheckInputs = [pkgs.cacert];
            env = pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
              GST_PLUGIN_SYSTEM_PATH_1_0 = pkgs.lib.makeSearchPathOutput "lib" "lib/gstreamer-1.0" (with pkgs.gst_all_1; [
                gstreamer
                gst-plugins-base
                gst-plugins-good
              ]);
            };
          });

        deny = craneLib.cargoDeny (commonArgs
          // {
            cargoExtraArgs = "";
            cargoDenyChecks = "bans licenses sources";
          });

        audit = craneLib.cargoAudit (commonArgs
          // {
            inherit (craneLib.crateNameFromCargoToml {inherit (commonArgs) src;}) pname version;
            inherit (inputs) advisory-db;
          });

        gnome-extension-typecheck =
          pkgs.runCommandLocal "dp2-gnome-extension-tsc" {
            nativeBuildInputs = [pkgs.typescript];
          } ''
            tsc --project ${extensionSrc}/tsconfig.json --noEmit
            touch "$out"
          '';

        gnome-extension-lint =
          pkgs.runCommandLocal "dp2-gnome-extension-oxlint" {
            nativeBuildInputs = [pkgs.oxlint];
          } ''
            oxlint --config ${extensionSrc}/oxlint.json --deny-warnings \
              ${extensionSrc}/src ${extensionSrc}/tests
            touch "$out"
          '';

        gnome-extension-test-typecheck =
          pkgs.runCommandLocal "dp2-gnome-extension-test-tsc" {
            nativeBuildInputs = [pkgs.typescript];
          } ''
            cp -r ${extensionSrc} src
            chmod -R u+w src
            ln -s ${extensionNodeModules}/node_modules src/node_modules
            tsc --project src/tsconfig.test.json
            touch "$out"
          '';

        gnome-extension-test =
          pkgs.runCommandLocal "dp2-gnome-extension-vitest" {
            nativeBuildInputs = [pkgs.nodejs];
          } ''
            cp -r ${extensionSrc} src
            chmod -R u+w src
            ln -s ${extensionNodeModules}/node_modules src/node_modules
            cd src
            HOME="$TMPDIR" node node_modules/vitest/vitest.mjs run
            touch "$out"
          '';
      }
      // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
        gpu-passes = gpuPasses;
        depth-model = depthModel;
        inference-child = inferenceChild;
        pipewire-integration = pipewireIntegration;
        settings-widgets = settingsWidgets;
      };
  };
}
