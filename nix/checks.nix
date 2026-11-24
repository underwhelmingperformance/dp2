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
    extensionSrc = builtins.path {
      name = "dp2-gnome-shell-extension-src";
      path = ../extensions + "/dp2@orangesquash.org.uk";
      filter = path: _type: baseNameOf path != "node_modules";
    };
    extensionNodeModules = pkgs.importNpmLock.buildNodeModules {
      npmRoot = extensionSrc;
      inherit (pkgs) nodejs;
    };
  in {
    checks = {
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

      tests = craneLib.cargoTest args;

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
    };
  };
}
