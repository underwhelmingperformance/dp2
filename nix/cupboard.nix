# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The targets that CI builds and publishes to the binary cache, as
# `docs/ci.md` describes: every check and every installable package.
{
  config,
  lib,
  ...
}: let
  runners = {
    aarch64-darwin = "macos-15";
    x86_64-linux = "ubuntu-24.04";
  };

  # Linux builds in two stages. The `build` cohort compiles the workspace once
  # and publishes the packages and the Cargo artifacts. The cohorts of the
  # `test` stage start afterwards and read those from the cache, so their jobs
  # run side by side without each compiling the workspace.
  #
  # Two jobs that build the same derivation at the same time both fail to
  # publish it when their outputs differ, so everything that uses the Rust
  # toolchain in the `build` stage is in one cohort.
  #
  # A check without an entry is in the `test` stage with a job of its own,
  # because a VM test or a model test needs most of a runner's memory.
  linuxCohorts = {
    build = {
      stage = "build";
      checks = ["audit" "build" "clippy" "deny" "doc" "reuse" "tests" "treefmt"];
    };
    extension = {
      stage = "test";
      checks = [
        "gnome-extension-lint"
        "gnome-extension-test"
        "gnome-extension-test-typecheck"
        "gnome-extension-typecheck"
      ];
    };
    rust = {
      stage = "test";
      checks = ["gpu-passes" "settings-widgets"];
    };
  };

  linuxCheck = name: let
    cohort = lib.findFirst (cohort: lib.elem name linuxCohorts.${cohort}.checks) null (lib.attrNames linuxCohorts);
  in
    if cohort == null
    then {
      stage = "test";
      cohort = name;
    }
    else {
      inherit cohort;
      inherit (linuxCohorts.${cohort}) stage;
    };

  # The macOS runners start five jobs at a time, so macOS builds everything in
  # one job of the `build` stage.
  place = system: linux:
    if lib.hasSuffix "-darwin" system
    then {
      stage = "build";
      cohort = system;
    }
    else {
      inherit (linux) stage;
      cohort = "${system}-${linux.cohort}";
    };

  target = system: output: linux: name: package:
    place system linux
    // {
      inherit system;
      attr = ".#${output}.${system}.${name}";
      rootDrvPath = package.drvPath;
      rootSuffix = "${system}/${output}-${name}";
      os = runners.${system};
    };

  checkTargets = system:
    lib.mapAttrsToList (name: target system "checks" (linuxCheck name) name) config.flake.checks.${system};

  # `default` is `dp2` again, and `demo-capture` records a desktop session.
  # The WebGPU runtime compiles ONNX Runtime, so it gets a job of its own.
  packageTargets = system:
    lib.mapAttrsToList
    (name:
      target system "packages" {
        stage = "build";
        cohort =
          if name == "onnxruntime-webgpu"
          then name
          else "build";
      }
      name)
    (removeAttrs config.flake.packages.${system} ["default" "demo-capture"]);

  targets = lib.concatMap (system: checkTargets system ++ packageTargets system) (lib.attrNames runners);

  stage = name: map (target: removeAttrs target ["stage"]) (lib.filter (target: target.stage == name) targets);
in {
  flake = {
    cupboardBuildOutputs = stage "build";
    cupboardTestOutputs = stage "test";
    cupboardOutputs = stage "build" ++ stage "test";

    # The jobs of a run ask the cache for their paths at the same moment, and
    # the cache answers 503 for about ten seconds when that load is too high.
    # Nix's default of five attempts ends within those ten seconds.
    cupboardNixConfig = "download-attempts = 10\n";
  };
}
