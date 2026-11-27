# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{self, ...}: let
  cameraSeatConfig."wireplumber.profiles".main."monitor.camera.seat-monitoring" = "disabled";

  mkServiceArgs = {
    cfg,
    lib,
    pkgs,
  }: let
    modelDirArg =
      if cfg.modelDir != null
      then ["--model-dir" (toString cfg.modelDir)]
      else ["--model-dir" "%h/.local/share/dp2/models"];
    providerArgs = ["--execution-provider" cfg.executionProvider];
    ortLibName =
      if pkgs.stdenv.hostPlatform.isDarwin
      then "libonnxruntime.dylib"
      else "libonnxruntime.so";
  in {
    execArgs = lib.escapeShellArgs (["run" "--idle"] ++ modelDirArg ++ providerArgs ++ cfg.extraArgs);
    ortEnv = lib.optional (cfg.onnxruntimePackage != null) "ORT_DYLIB_PATH=${cfg.onnxruntimePackage}/lib/${ortLibName}";
  };

  mkOptions = {
    lib,
    pkg,
    extPkg,
    settingsPkg,
    installGnomeDesc,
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
      pkg = self.packages.${pkgs.stdenv.hostPlatform.system}.dp2;
      extPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.gnome-shell-extension;
      settingsPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.dp2-settings;
      inherit (mkServiceArgs {inherit cfg lib pkgs;}) execArgs ortEnv;
    in {
      options.services.dp2 = mkOptions {
        inherit lib pkg extPkg settingsPkg;
        installGnomeDesc = "Whether to install the dp2 GNOME Shell extension system-wide.";
      };

      config = lib.mkIf cfg.enable {
        services.pipewire.wireplumber.extraConfig."90-dp2-camera-seat" =
          lib.mkIf cfg.allowCamerasWithoutActiveSeat cameraSeatConfig;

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

        systemd.user.services.dp2 = {
          description = "Depth Pro 2 PipeWire Virtual Camera Daemon";
          requires = ["dp2.socket"];
          after = ["dp2.socket" "pipewire.service" "wireplumber.service"];
          wants = ["pipewire.service"];
          serviceConfig =
            {
              Type = "simple";
              ExecStart = "${lib.getExe cfg.package} ${execArgs}";
              Restart = "on-failure";
              RestartSec = "2s";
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
      pkg = self.packages.${pkgs.stdenv.hostPlatform.system}.dp2;
      extPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.gnome-shell-extension;
      settingsPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.dp2-settings;
      inherit (mkServiceArgs {inherit cfg lib pkgs;}) execArgs ortEnv;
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

        systemd.user.services.dp2 = {
          Unit = {
            Description = "Depth Pro 2 PipeWire Virtual Camera Daemon";
            Requires = ["dp2.socket"];
            After = ["dp2.socket" "pipewire.service" "wireplumber.service"];
            Wants = ["pipewire.service"];
          };
          Service =
            {
              Type = "simple";
              ExecStart = "${lib.getExe cfg.package} ${execArgs}";
              Restart = "on-failure";
              RestartSec = "2s";
            }
            // lib.optionalAttrs (ortEnv != []) {
              Environment = ortEnv;
            };
        };
      };
    };
  };
}
