# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{self, ...}: let
  cameraSeatConfig."wireplumber.profiles".main."monitor.camera.seat-monitoring" = "disabled";

  mkServiceArgs = {
    cfg,
    lib,
    packages,
    pkgs,
  }: let
    modelDirArg =
      if cfg.modelDir != null
      then ["--model-dir" (toString cfg.modelDir)]
      else ["--model-dir" "%h/.local/share/dp2/models"];
    providerArgs = ["--execution-provider" cfg.executionProvider];
    inherit (cfg.executionProviders) migraphx webgpu;
    migraphxPackage = packages.onnxruntime-migraphx.override {inherit (migraphx) gpuTarget;};
    releaseMatches =
      migraphx.enable
      && migraphx.releasedModels
      && migraphx.gpuTarget == "gfx1152"
      && migraphxPackage.version == "1.0.0"
      && migraphxPackage.rocmVersion == "10.2.0"
      && cfg.onnxruntimePackage == null
      && pkgs.onnxruntime.version == "1.27.1";
    releaseRepo = "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/feb41e6075fd295590ea47619c039aef59cfb929";
    streamingModel = pkgs.fetchurl {
      url = "${releaseRepo}/onnx/model_stream4_fp16.onnx";
      hash = "sha256-YsMkB8StYGGTY2Pud7DQQEHHNitS+XZvv+sXcHhFd+0=";
    };
    modelLicence = pkgs.fetchurl {
      url = "${releaseRepo}/LICENSE";
      hash = "sha256-NDxQg3924lNkQLj9D69QOM916IO0kzS3mi+Cb1VRDFs=";
    };
    releasedModels = pkgs.runCommandLocal "dp2-migraphx-released-models" {} ''
      mkdir -p "$out"
      cp ${streamingModel} "$out/depthpro2-s-stream4.onnx"
      cp ${modelLicence} "$out/LICENSE"
      cat > "$out/NOTICE" <<'EOF'
      Apple Machine Learning Research Model is licensed under the Apple Machine
      Learning Research Model License Agreement.

      depthpro2-s-stream4.onnx is an unofficial Model Derivative of DepthPro2-S.
      Christian Engel exported it to ONNX, removed the focal-length network,
      added streaming state tensors and converted most weights to half precision.
      Source: ${releaseRepo}/onnx/model_stream4_fp16.onnx
      EOF
    '';
    releasedModelArgs =
      lib.optionals releaseMatches ["--migraphx-fp16-model-dir" (toString releasedModels)];
    webgpuPackage = packages.onnxruntime-webgpu;
    pluginArgs =
      lib.optionals migraphx.enable [
        "--provider-library"
        "migraphx-ep=${migraphxPackage}/${migraphxPackage.pluginPath}"
      ]
      ++ lib.optionals webgpu.enable [
        "--provider-library"
        "${webgpuPackage}/${webgpuPackage.pluginPath}"
      ];
    memoryArgs = lib.concatLists (lib.mapAttrsToList
      (flag: limit: lib.optionals (limit != null) ["--${flag}" (toString limit)])
      {
        child-memory-max = cfg.childMemoryMax;
        inference-memory-max = cfg.inferenceMemoryMax;
        variant-worker-memory-max = cfg.variantWorkerMemoryMax;
      });
    ortLibName =
      if pkgs.stdenv.hostPlatform.isDarwin
      then "libonnxruntime.dylib"
      else "libonnxruntime.so";
  in {
    execArgs = lib.escapeShellArgs (["run" "--idle"] ++ modelDirArg ++ providerArgs ++ pluginArgs ++ memoryArgs ++ releasedModelArgs ++ cfg.extraArgs);
    ortEnv = lib.optional (cfg.onnxruntimePackage != null) "ORT_DYLIB_PATH=${cfg.onnxruntimePackage}/lib/${ortLibName}";
  };

  mkMemoryMaxOption = lib: description:
    lib.mkOption {
      type = lib.types.nullOr (lib.types.oneOf [
        lib.types.ints.positive
        (lib.types.strMatching "infinity|[0-9]*[1-9][0-9]*([KMGTPE](iB)?|B)?")
      ]);
      default = null;
      example = "8G";
      description = ''
        ${description}
        Use bytes, a binary unit such as 8G or 8GiB, or infinity.
      '';
    };

  cpuSlice = "app-dp2";
  cpuSliceDescription = "CPU budget for Depth Camera and its inference workers";
  cpuSliceConfig = cfg:
    {CPUWeight = 20;}
    // (
      if cfg.cpuQuotaPercent == null
      then {}
      else {CPUQuota = "${toString cfg.cpuQuotaPercent}%";}
    );

  mkOptions = {
    lib,
    pkg,
    extPkg,
    settingsPkg,
    installGnomeDesc,
    migraphxOptions ? {},
  }: {
    enable = lib.mkEnableOption "Depth Pro 2 PipeWire virtual camera user service";

    package = lib.mkOption {
      type = lib.types.package;
      default = pkg;
      description = "The dp2 package to install and run.";
    };

    extensionPackage = lib.mkOption {
      type = lib.types.package;
      default = extPkg;
      description = "The GNOME Shell extension package for dp2.";
    };

    settingsPackage = lib.mkOption {
      type = lib.types.package;
      default = settingsPkg;
      description = "The Depth Camera settings application.";
    };

    installSettings = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Whether to install the Depth Camera settings application.";
    };

    installGnomeExtension = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = installGnomeDesc;
    };

    allowCamerasWithoutActiveSeat = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Allow WirePlumber to discover cameras without an active local session.
        Clients with camera permissions can then reach cameras without an active seat.
      '';
    };

    modelDir = lib.mkOption {
      type = lib.types.nullOr lib.types.path;
      default = null;
      description = "Directory containing Depth Pro 2 ONNX models. Defaults to ~/.local/share/dp2/models.";
    };

    executionProvider = lib.mkOption {
      type = lib.types.enum ["auto" "cuda" "migraphx" "openvino" "webgpu" "coreml" "cpu"];
      default = "auto";
      description = "ONNX Runtime execution provider preference. Defaults to auto (tries GPU providers before CPU).";
    };

    executionProviders = {
      migraphx =
        {
          enable = lib.mkEnableOption "the AMD MIGraphX execution provider plugin";
          releasedModels = lib.mkEnableOption ''
            the released mixed-precision Depth Pro 2 models for the supported
            MIGraphX runtime. The model licence permits research use
          '';
          gpuTarget = lib.mkOption {
            type = lib.types.enum ["gfx1151" "gfx1152"];
            default = "gfx1152";
            description = "AMD GPU target for the ROCm device libraries.";
          };
        }
        // migraphxOptions;
      webgpu.enable = lib.mkEnableOption "the WebGPU execution provider plugin";
    };

    childMemoryMax = mkMemoryMaxOption lib ''
      Override both child memory limits unless a specific limit is set.
    '';

    inferenceMemoryMax = mkMemoryMaxOption lib ''
      Memory limit for each inference child. The daemon supplies the default.
    '';

    variantWorkerMemoryMax = mkMemoryMaxOption lib ''
      Memory limit for each child that calibrates and converts models.
      The daemon supplies the default.
    '';

    cpuQuotaPercent = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = 400;
      description = ''
        Combined CPU quota for the daemon and its inference workers.
        100 means one logical CPU. Set to null to remove the quota.
      '';
    };

    onnxruntimePackage = lib.mkOption {
      type = lib.types.nullOr lib.types.package;
      default = null;
      description = "Optional ONNX Runtime package (for example with cudaSupport enabled) overriding ORT_DYLIB_PATH.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [];
      description = "Additional command-line arguments passed to `dp2 run`.";
    };
  };
in {
  flake = {
    nixosModules.default = {
      config,
      lib,
      pkgs,
      ...
    }: let
      cfg = config.services.dp2;
      packages = self.packages.${pkgs.stdenv.hostPlatform.system};
      pkg = packages.dp2;
      extPkg = packages.gnome-shell-extension;
      settingsPkg = packages.dp2-settings;
      inherit (mkServiceArgs {inherit cfg lib packages pkgs;}) execArgs ortEnv;
    in {
      options.services.dp2 = mkOptions {
        inherit lib pkg extPkg settingsPkg;
        installGnomeDesc = "Whether to install the dp2 GNOME Shell extension system-wide.";
        migraphxOptions.users = lib.mkOption {
          type = lib.types.listOf lib.types.str;
          default = [];
          description = "Accounts that need render group membership to use MIGraphX outside an active local session.";
        };
      };

      config = lib.mkIf cfg.enable {
        services.pipewire.wireplumber.extraConfig."90-dp2-camera-seat" =
          lib.mkIf cfg.allowCamerasWithoutActiveSeat cameraSeatConfig;
        users.groups.render = lib.mkIf cfg.executionProviders.migraphx.enable {};
        users.users =
          lib.mkIf cfg.executionProviders.migraphx.enable (lib.genAttrs
            cfg.executionProviders.migraphx.users (_: {extraGroups = ["render"];}));
        services.udev.packages = lib.mkIf cfg.executionProviders.migraphx.enable [
          (pkgs.writeTextDir "lib/udev/rules.d/70-dp2-migraphx.rules" ''
            KERNEL=="kfd", GROUP="render", MODE="0660", TAG+="uaccess"
          '')
        ];

        environment.systemPackages =
          [
            cfg.package
          ]
          ++ lib.optional cfg.installSettings cfg.settingsPackage
          ++ lib.optional cfg.installGnomeExtension cfg.extensionPackage;

        systemd.user.sockets.dp2 = {
          description = "Depth Pro 2 PipeWire Virtual Camera Varlink Socket";
          wantedBy = ["sockets.target"];
          socketConfig = {
            ListenStream = "%t/uk.org.orangesquash.dp2";
            SocketMode = "0600";
          };
        };

        systemd.user.slices.${cpuSlice} = {
          description = cpuSliceDescription;
          sliceConfig = cpuSliceConfig cfg;
        };

        systemd.user.services.dp2 = {
          description = "Depth Pro 2 PipeWire Virtual Camera Daemon";
          requires = ["dp2.socket"];
          after = ["dp2.socket" "pipewire.service" "wireplumber.service"];
          wants = ["pipewire.service"];
          serviceConfig =
            {
              Type = "notify";
              ExecStart = "${lib.getExe cfg.package} ${execArgs}";
              Restart = "on-failure";
              RestartSec = "2s";
              Slice = "${cpuSlice}.slice";
            }
            // lib.optionalAttrs (ortEnv != []) {
              Environment = ortEnv;
            };
        };
      };
    };

    homeManagerModules.default = {
      config,
      lib,
      pkgs,
      ...
    }: let
      cfg = config.services.dp2;
      packages = self.packages.${pkgs.stdenv.hostPlatform.system};
      pkg = packages.dp2;
      extPkg = packages.gnome-shell-extension;
      settingsPkg = packages.dp2-settings;
      inherit (mkServiceArgs {inherit cfg lib packages pkgs;}) execArgs ortEnv;
    in {
      options.services.dp2 = mkOptions {
        inherit lib pkg extPkg settingsPkg;
        installGnomeDesc = "Whether to install the dp2 GNOME Shell extension in XDG data.";
      };

      config = lib.mkIf cfg.enable {
        xdg.configFile."wireplumber/wireplumber.conf.d/90-dp2-camera-seat.conf" = lib.mkIf cfg.allowCamerasWithoutActiveSeat {
          text = builtins.toJSON cameraSeatConfig;
        };

        home.packages =
          [
            cfg.package
          ]
          ++ lib.optional cfg.installSettings cfg.settingsPackage;

        xdg.dataFile."gnome-shell/extensions/dp2@orangesquash.org.uk" = lib.mkIf cfg.installGnomeExtension {
          source = "${cfg.extensionPackage}/share/gnome-shell/extensions/dp2@orangesquash.org.uk";
          recursive = true;
        };

        systemd.user.sockets.dp2 = {
          Unit.Description = "Depth Pro 2 PipeWire Virtual Camera Varlink Socket";
          Socket = {
            ListenStream = "%t/uk.org.orangesquash.dp2";
            SocketMode = "0600";
          };
          Install.WantedBy = ["sockets.target"];
        };

        systemd.user.slices.${cpuSlice} = {
          Unit.Description = cpuSliceDescription;
          Slice = cpuSliceConfig cfg;
        };

        systemd.user.services.dp2 = {
          Unit = {
            Description = "Depth Pro 2 PipeWire Virtual Camera Daemon";
            Requires = ["dp2.socket"];
            After = ["dp2.socket" "pipewire.service" "wireplumber.service"];
            Wants = ["pipewire.service"];
          };
          Service =
            {
              Type = "notify";
              ExecStart = "${lib.getExe cfg.package} ${execArgs}";
              Restart = "on-failure";
              RestartSec = "2s";
              Slice = "${cpuSlice}.slice";
            }
            // lib.optionalAttrs (ortEnv != []) {
              Environment = ortEnv;
            };
        };
      };
    };
  };
}
