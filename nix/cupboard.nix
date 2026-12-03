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

  # Linux targets that share a job. A target without an entry gets a job of
  # its own, because a VM test or a model test needs most of a runner's
  # memory.
  linuxCohorts = {
    lint = ["audit" "deny" "reuse" "treefmt"];
    rust = ["clippy" "doc" "gpu-passes" "settings-widgets" "tests"];
    packages = [
      "build"
      "gnome-extension-lint"
      "gnome-extension-test"
      "gnome-extension-test-typecheck"
      "gnome-extension-typecheck"
    ];
  };

  checkCohort = name:
    lib.findFirst (cohort: lib.elem name linuxCohorts.${cohort}) name (lib.attrNames linuxCohorts);

  # The macOS runners start five jobs at a time, so macOS builds in one job.
  cohortFor = system: cohort:
    if lib.hasSuffix "-darwin" system
    then system
    else "${system}-${cohort}";

  target = system: output: cohort: name: package: {
    inherit system;
    attr = ".#${output}.${system}.${name}";
    rootDrvPath = package.drvPath;
    rootSuffix = "${system}/${output}-${name}";
    os = runners.${system};
    cohort = cohortFor system cohort;
  };

  checkTargets = system:
    lib.mapAttrsToList (name: target system "checks" (checkCohort name) name) config.flake.checks.${system};

  # `default` is `dp2` again, and `demo-capture` records a desktop session.
  # The WebGPU runtime compiles ONNX Runtime, so it gets a job of its own.
  packageTargets = system:
    lib.mapAttrsToList
    (name:
      target system "packages" (
        if name == "onnxruntime-webgpu"
        then name
        else "packages"
      )
      name)
    (removeAttrs config.flake.packages.${system} ["default" "demo-capture"]);
in {
  flake = {
    cupboardOutputs =
      lib.concatMap (system: checkTargets system ++ packageTargets system) (lib.attrNames runners);

    # The jobs of a run ask the cache for their paths at the same moment, and
    # the cache answers 503 for about ten seconds when that load is too high.
    # Nix's default of five attempts ends within those ten seconds.
    cupboardNixConfig = "download-attempts = 10\n";
  };
}
