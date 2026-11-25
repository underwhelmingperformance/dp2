# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{
  buildFHSEnv,
  fetchurl,
  lib,
  stdenvNoCC,
}: let
  sources = lib.importJSON ./sources.json;
  inherit (stdenvNoCC.hostPlatform) isLinux system;

  platform =
    sources.platforms.${system}
    or (throw "wrapscallion: unsupported system ${system}");

  meta = {
    description = "Linter for Conventional Commit messages and 72-column bodies";
    homepage = "https://github.com/underwhelmingperformance/wrapscallion";
    license = lib.licenses.mit;
    platforms = builtins.attrNames sources.platforms;
    mainProgram = "wrapscallion";
  };

  binary = stdenvNoCC.mkDerivation {
    pname = "wrapscallion-binary";
    inherit (sources) version;
    inherit meta;

    src = fetchurl {
      inherit (platform) url hash;
    };

    dontUnpack = true;

    installPhase = ''
      runHook preInstall
      install -Dm755 "$src" "$out/bin/wrapscallion"
      runHook postInstall
    '';

    # The Linux binary expects a standard loader path, so it only runs inside
    # the environment below.
    doInstallCheck = !isLinux;

    installCheckPhase = ''
      runHook preInstallCheck
      "$out/bin/wrapscallion" --help >/dev/null
      runHook postInstallCheck
    '';
  };
in
  if isLinux
  then
    # `deno compile` embeds the program in the executable, and patchelf breaks
    # the embedding, so the binary runs unmodified in an FHS environment.
    buildFHSEnv {
      pname = "wrapscallion";
      inherit (sources) version;
      targetPkgs = pkgs: [pkgs.stdenv.cc.cc.lib];
      runScript = "${binary}/bin/wrapscallion";
      inherit meta;
    }
  else binary
