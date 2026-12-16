# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
_: {
  perSystem = {
    config,
    pkgs,
    ...
  }: let
    inherit (pkgs) lib;
    inherit (config.dp2) craneLib commonArgs cargoArtifacts;

    ortLibName =
      if pkgs.stdenv.hostPlatform.isDarwin
      then "libonnxruntime.dylib"
      else "libonnxruntime.so";

    # The plugins that play imported videos: playbin3, appsink and
    # videoconvertscale come from the core and base sets, the WebM demuxer and
    # libvpx decoders from good, other software codecs from libav, and the
    # VA-API hardware decoders from bad.
    gstreamerPlugins = with pkgs.gst_all_1; [
      gstreamer
      gst-plugins-base
      gst-plugins-good
      gst-plugins-bad
      gst-libav
    ];

    dp2Unwrapped = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        cargoExtraArgs = "--locked --package dp2";
        doCheck = false;
        meta = {
          description = "PipeWire virtual camera powered by Depth Pro 2 and Varlink";
          homepage = "https://github.com/underwhelmingperformance/dp2";
          license = pkgs.lib.licenses.gpl3Plus;
          platforms = pkgs.lib.platforms.unix;
          mainProgram = "dp2";
        };
      });

    dp2Wrapped = pkgs.symlinkJoin {
      name = "dp2-${dp2Unwrapped.version}";
      paths = [dp2Unwrapped];
      nativeBuildInputs = [pkgs.makeWrapper];
      postBuild = ''
        wrapProgram "$out/bin/dp2" \
          --set-default ORT_DYLIB_PATH "${pkgs.onnxruntime}/lib/${ortLibName}" \
          --set-default ORT_DISABLE_TELEMETRY 1 \
          ${lib.optionalString pkgs.stdenv.hostPlatform.isLinux "--suffix LD_LIBRARY_PATH : ${lib.makeLibraryPath [pkgs.vulkan-loader]}"} \
          ${lib.optionalString pkgs.stdenv.hostPlatform.isLinux "--prefix GST_PLUGIN_SYSTEM_PATH_1_0 : ${lib.makeSearchPathOutput "lib" "lib/gstreamer-1.0" gstreamerPlugins}"}

        ${lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
          mkdir -p "$out/share/systemd/user"
          cat > "$out/share/systemd/user/dp2.socket" <<'EOF'
          [Unit]
          Description=Depth Pro 2 PipeWire Virtual Camera Varlink Socket

          [Socket]
          ListenStream=%t/uk.org.orangesquash.dp2
          SocketMode=0600

          [Install]
          WantedBy=sockets.target
          EOF

          cat > "$out/share/systemd/user/app-dp2.slice" <<'EOF'
          [Unit]
          Description=CPU budget for Depth Camera and its inference workers

          [Slice]
          CPUWeight=20
          CPUQuota=400%
          EOF

          cat > "$out/share/systemd/user/dp2.service" <<EOF
          [Unit]
          Description=Depth Pro 2 PipeWire Virtual Camera Daemon
          Requires=dp2.socket
          After=dp2.socket pipewire.service wireplumber.service
          Wants=pipewire.service

          [Service]
          Type=notify
          Slice=app-dp2.slice
          ExecStart=$out/bin/dp2 run --idle --model-dir %h/.local/share/dp2/models
          Restart=on-failure
          RestartSec=2s
          EOF
        ''}
      '';
      inherit (dp2Unwrapped) meta;
    };

    dp2TestHub = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        pname = "dp2-test-hub";
        cargoExtraArgs = "--locked --package dp2-test-hub";
        doCheck = false;
        meta = {
          description = "Hugging Face Hub stand-in that serves local model files for dp2 tests";
          license = pkgs.lib.licenses.gpl3Plus;
          platforms = pkgs.lib.platforms.unix;
          mainProgram = "dp2-test-hub";
        };
      });

    dp2TestCamera = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        pname = "dp2-test-camera";
        cargoExtraArgs = "--locked --package dp2-test-camera";
        doCheck = false;
        meta = {
          description = "PipeWire camera with udmabuf DMA-BUF buffers for dp2's VM tests";
          license = pkgs.lib.licenses.gpl3Plus;
          platforms = pkgs.lib.platforms.unix;
          mainProgram = "dp2-test-camera";
        };
      });

    dp2Settings = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        pname = "dp2-settings";
        cargoExtraArgs = "--locked --package dp2-settings";
        doCheck = false;
        nativeBuildInputs =
          commonArgs.nativeBuildInputs
          ++ [
            pkgs.gettext
            pkgs.wrapGAppsHook4
          ];
        preFixup = let
          plugins = with pkgs.gst_all_1; [
            gstreamer.out
            gst-plugins-base
            gst-plugins-rs
            pkgs.pipewire
          ];
        in ''
          gappsWrapperArgs+=(--prefix GST_PLUGIN_SYSTEM_PATH_1_0 : ${lib.makeSearchPath "lib/gstreamer-1.0" plugins})
        '';
        DP2_SETTINGS_LOCALE_DIR = "${placeholder "out"}/share/locale";
        postInstall = ''
          data=crates/dp2-settings/data
          install -Dm644 "$data/uk.org.orangesquash.dp2.Settings.desktop" \
            "$out/share/applications/uk.org.orangesquash.dp2.Settings.desktop"
          install -Dm644 "$data/icons/hicolor/scalable/apps/uk.org.orangesquash.dp2.Settings.svg" \
            "$out/share/icons/hicolor/scalable/apps/uk.org.orangesquash.dp2.Settings.svg"
          mkdir -p "$out/share/dbus-1/services"
          substitute "$data/uk.org.orangesquash.dp2.Settings.service.in" \
            "$out/share/dbus-1/services/uk.org.orangesquash.dp2.Settings.service" \
            --replace-fail "@bindir@" "$out/bin"

          po=crates/dp2-settings/po
          for lang in $(cat "$po/LINGUAS"); do
            mkdir -p "$out/share/locale/$lang/LC_MESSAGES"
            msgfmt --check -o "$out/share/locale/$lang/LC_MESSAGES/dp2-settings.mo" "$po/$lang.po"
          done
        '';
        meta = {
          description = "Settings application for the dp2 depth camera";
          homepage = "https://github.com/underwhelmingperformance/dp2";
          license = pkgs.lib.licenses.gpl3Plus;
          platforms = pkgs.lib.platforms.linux;
          mainProgram = "dp2-settings";
        };
      });

    coglApi = pkgs.mutter.libmutter_api_version;

    shellPreview = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        pname = "dp2-shell-preview";
        cargoExtraArgs = "--locked --package dp2-shell-preview";
        doCheck = false;
        nativeBuildInputs = commonArgs.nativeBuildInputs ++ [pkgs.gobject-introspection];
        postInstall = ''
          mkdir -p "$out/lib/girepository-1.0"
          g-ir-scanner \
            --namespace=Dp2 --nsversion=1.0 \
            --identifier-prefix=Dp2 --symbol-prefix=dp2 \
            --add-include-path="${pkgs.mutter.libdir}" \
            --add-include-path="${lib.getDev pkgs.glib}/share/gir-1.0" \
            --add-include-path="${lib.getDev pkgs.graphene}/share/gir-1.0" \
            --include-uninstalled="${pkgs.mutter.libdir}/Cogl-${coglApi}.gir" \
            --pkg="mutter-cogl-${coglApi}" --pkg="mutter-mtk-${coglApi}" \
            --library=dp2_shell_preview --library-path="$out/lib" \
            --output=Dp2-1.0.gir ${../crates/dp2-shell-preview/src/cogl.h}
          g-ir-compiler \
            --includedir="${pkgs.mutter.libdir}" \
            --includedir="${lib.getDev pkgs.glib}/share/gir-1.0" \
            --includedir="${lib.getDev pkgs.graphene}/share/gir-1.0" \
            --output="$out/lib/girepository-1.0/Dp2-1.0.typelib" Dp2-1.0.gir
        '';
        meta.platforms = lib.platforms.linux;
      });

    dp2WireTs = craneLib.buildPackage (commonArgs
      // {
        inherit cargoArtifacts;
        pname = "dp2-wire-ts";
        cargoExtraArgs = "--locked --package dp2-wire-ts";
        doCheck = false;
        meta = {
          description = "Generates the dp2 GNOME Shell extension's wire schemas";
          license = pkgs.lib.licenses.gpl3Plus;
          platforms = pkgs.lib.platforms.unix;
          mainProgram = "dp2-wire-ts";
        };
      });

    extensionSrc = pkgs.runCommandLocal "dp2-gnome-shell-extension-src" {} ''
      cp -r ${builtins.path {
        name = "dp2-gnome-shell-extension-raw-src";
        path = ../extensions + "/dp2@orangesquash.org.uk";
        filter = path: _type: baseNameOf path != "node_modules";
      }} "$out"
      chmod -R u+w "$out"
      ${lib.getExe dp2WireTs} "$out/src/generated/wire.ts"
    '';

    extensionNodeModules = pkgs.importNpmLock.buildNodeModules {
      npmRoot = ../extensions + "/dp2@orangesquash.org.uk";
      inherit (pkgs) nodejs;
    };

    gnomeShellExtension = pkgs.stdenvNoCC.mkDerivation {
      pname = "gnome-shell-extension-dp2";
      version = "0.1.0";
      src = extensionSrc;

      nativeBuildInputs = [pkgs.gettext pkgs.typescript];

      buildPhase = ''
        runHook preBuild
        ln -s ${extensionNodeModules}/node_modules node_modules
        tsc --project tsconfig.json --outDir dist
        runHook postBuild
      '';

      installPhase = ''
        runHook preInstall
        extDir="$out/share/gnome-shell/extensions/dp2@orangesquash.org.uk"
        mkdir -p "$extDir"
        cp metadata.json stylesheet.css "$extDir/"
        cp -r dist/. "$extDir/"
        mkdir "$extDir/native"
        ln -s "${shellPreview}/lib" "$extDir/native/${coglApi}"
        for lang in $(cat po/LINGUAS); do
          mkdir -p "$extDir/locale/$lang/LC_MESSAGES"
          msgfmt --check -o "$extDir/locale/$lang/LC_MESSAGES/dp2-shell-extension.mo" "po/$lang.po"
        done
        runHook postInstall
      '';

      passthru.extensionUuid = "dp2@orangesquash.org.uk";

      meta = {
        description = "GNOME Shell top-bar extension for Depth Pro 2 virtual camera";
        homepage = "https://github.com/underwhelmingperformance/dp2";
        license = pkgs.lib.licenses.gpl3Plus;
        platforms = pkgs.lib.platforms.linux;
      };
    };
  in {
    dp2 = {
      inherit extensionSrc extensionNodeModules;
    };

    packages =
      {
        default = dp2Wrapped;
        dp2 = dp2Wrapped;
        dp2-unwrapped = dp2Unwrapped;
        dp2-test-camera = dp2TestCamera;
        dp2-test-hub = dp2TestHub;
        dp2-wire-ts = dp2WireTs;
      }
      // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
        dp2-settings = dp2Settings;
        dp2-shell-preview = shellPreview;
        gnome-shell-extension = gnomeShellExtension;
        onnxruntime-webgpu = pkgs.callPackage ./onnxruntime-webgpu.nix {};
      }
      // lib.optionalAttrs (pkgs.stdenv.hostPlatform.system == "x86_64-linux") {
        onnxruntime-migraphx = pkgs.callPackage ./onnxruntime-migraphx.nix {};
      };

    apps.default = {
      type = "app";
      program = lib.getExe dp2Wrapped;
    };
  };
}
