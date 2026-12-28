# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: {
  options.perSystem = flake-parts-lib.mkPerSystemOption (_: let
    t = lib.types;
  in {
    options.dp2 = {
      rustToolchain = lib.mkOption {
        type = t.package;
        description = "Rust toolchain for building";
      };

      rustfmtNightly = lib.mkOption {
        type = t.package;
        description = "Nightly rustfmt for unstable options";
      };

      rustfmtBin = lib.mkOption {
        type = t.str;
        description = "Path to nightly rustfmt binary";
      };

      craneLib = lib.mkOption {
        type = t.raw;
        description = "Crane library configured with the toolchain";
      };

      commonArgs = lib.mkOption {
        type = t.attrsOf t.raw;
        description = "Shared Crane build arguments";
      };

      cargoArtifacts = lib.mkOption {
        type = t.package;
        description = "Pre-built Cargo dependencies for the release package";
      };

      checkArgs = lib.mkOption {
        type = t.attrsOf t.raw;
        description = "Crane build arguments for the checks";
      };

      checkArtifacts = lib.mkOption {
        type = t.package;
        description = "Pre-built Cargo dependencies for the checks";
      };

      wrapscallion = lib.mkOption {
        type = t.package;
        description = "Commit message linter";
      };

      extensionSrc = lib.mkOption {
        type = t.package;
        description = "The GNOME Shell extension's source with its generated wire schemas";
      };

      extensionNodeModules = lib.mkOption {
        type = t.package;
        description = "The GNOME Shell extension's npm development dependencies";
      };

      devShellDigest = lib.mkOption {
        type = t.package;
        description = "Program that prints a digest of the files that define the development shell";
      };

      testModels = lib.mkOption {
        type = t.attrsOf t.package;
        description = "Depth Pro 2 models that the tests run";
      };

      testVideo = lib.mkOption {
        type = t.package;
        description = "Video file used by the PipeWire tests";
      };
    };
  });

  config.perSystem = {
    config,
    pkgs,
    system,
    ...
  }: let
    fenixPkgs = inputs.fenix.packages.${system};
    rustfmtNightly = fenixPkgs.latest.rustfmt;

    rustToolchain = fenixPkgs.stable.withComponents [
      "cargo"
      "clippy"
      "rust-analyzer"
      "rust-src"
      "rustc"
    ];

    craneLib = (inputs.crane.mkLib pkgs).overrideToolchain rustToolchain;

    linuxBuildInputs = lib.optionals pkgs.stdenv.hostPlatform.isLinux [
      pkgs.gst_all_1.gst-plugins-base
      pkgs.gst_all_1.gstreamer
      pkgs.gtk4
      pkgs.libadwaita
      pkgs.libva
      pkgs.libGL
      pkgs.mutter
      pkgs.pipewire
    ];

    linuxNativeBuildInputs = lib.optionals pkgs.stdenv.hostPlatform.isLinux [
      pkgs.pkg-config
      pkgs.rustPlatform.bindgenHook
    ];

    # rustc writes the absolute path of each source file into panic messages
    # and debug information, and generated sources are in the build directory.
    # Nix gives every build a directory of its own, which only its Linux
    # sandbox presents as `/build`, so without this flag two builds on macOS
    # or outside the sandbox produce different binaries.
    #
    # A wrapper adds the flag because Cargo recompiles every crate when
    # RUSTFLAGS change, and the dependencies are built in another derivation,
    # which has another directory.
    remapBuildDirectory = pkgs.writeShellScript "rustc-remap-build-directory" ''
      exec "$@" --remap-path-prefix="$NIX_BUILD_TOP=/build"
    '';
  in {
    # nixpkgs' microsoft-gsl builds its tests with -Werror, and the
    # current darwin clang rejects gsl/util under its lifetime-safety
    # suggestions, which breaks onnxruntime (and so dp2) on darwin.
    # GSL is header-only; skip its tests there until nixpkgs fixes it.
    _module.args.pkgs = import inputs.nixpkgs {
      inherit system;
      overlays = [
        (_final: prev: {
          microsoft-gsl =
            if prev.stdenv.hostPlatform.isDarwin
            then prev.microsoft-gsl.overrideAttrs {doCheck = false;}
            else prev.microsoft-gsl;
        })
      ];
    };

    dp2 = {
      inherit craneLib rustfmtNightly rustToolchain;

      commonArgs =
        {
          src = lib.fileset.toSource {
            root = ../.;
            fileset = lib.fileset.unions [
              (craneLib.fileset.commonCargoSources ../.)
              ../crates/dp2-settings/data
              ../crates/dp2-settings/po
              ../crates/dp2-gpu/shaders
              ../crates/dp2-graph/proto
              ../crates/dp2-wire-ts/testdata
            ];
          };
          strictDeps = true;
          cargoExtraArgs = "--locked --workspace";
          RUSTC_WRAPPER = remapBuildDirectory;
          nativeBuildInputs = linuxNativeBuildInputs;
          buildInputs = linuxBuildInputs;
        }
        // lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
          NIX_CC_WRAPPER_SUPPRESS_TARGET_WARNING = 1;
        };

      cargoArtifacts = craneLib.buildDepsOnly config.dp2.commonArgs;

      checkArgs = config.dp2.commonArgs // {CARGO_PROFILE = "dev";};
      checkArtifacts = craneLib.buildDepsOnly config.dp2.checkArgs;

      rustfmtBin = lib.getExe' rustfmtNightly "rustfmt";

      wrapscallion = pkgs.callPackage ./wrapscallion/package.nix {};

      testModels = {
        small = pkgs.fetchurl {
          name = "depthpro2-s.onnx";
          url = "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/feb41e6075fd295590ea47619c039aef59cfb929/onnx/model.onnx";
          hash = "sha256-hihlV45D9bIS8ANAD2HOahjr70Dj/hlhssR+QcwPXy8=";
        };
        smallStream4 = pkgs.fetchurl {
          name = "depthpro2-s-stream4.onnx";
          url = "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/feb41e6075fd295590ea47619c039aef59cfb929/onnx/model_stream4.onnx";
          hash = "sha256-kijf8FyIh1TdJMZ0h+zZDOOy+FhxGbn+ZyPQEjUeTkU=";
        };
        base = pkgs.fetchurl {
          name = "depthpro2-b.onnx";
          url = "https://huggingface.co/christianengel/DepthPro2-B-ONNX/resolve/ff8dceef904da6e026011760bc162bede72bbf61/onnx/model.onnx";
          hash = "sha256-OgvyUNCrdVxpozQDE7Y7/CaF8zt5CEd+EfCJmBGgnkk=";
        };
      };

      testVideo = pkgs.fetchurl {
        name = "flower.webm";
        url = "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.webm";
        hash = "sha256-xvijSJUzlVmKmnO5urFnZDZBB5e86fOY9L4VMdbnbdo=";
      };

      devShellDigest = pkgs.writeShellApplication {
        name = "dev-shell-digest";
        runtimeInputs = [pkgs.coreutils pkgs.findutils pkgs.git];
        text = ''
          cd "$(git rev-parse --show-toplevel)"
          git ls-files -z flake.nix flake.lock nix |
            LC_ALL=C sort -z |
            while IFS= read -r -d "" file; do
              printf '%s\n' "$file"
              cat "$file"
              printf '\n'
            done |
            sha256sum |
            cut -d ' ' -f 1
        '';
      };
    };
  };
}
