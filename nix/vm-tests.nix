# SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
#
# SPDX-License-Identifier: GPL-3.0-or-later
{self, ...}: {
  perSystem = {
    config,
    pkgs,
    ...
  }: let
    inherit (pkgs) lib;
    isLinux = pkgs.stdenv.hostPlatform.isLinux;

    modelStream4 = pkgs.fetchurl {
      name = "depthpro2-s-stream4.onnx";
      url = "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/main/onnx/model_stream4.onnx";
      hash = "sha256-kijf8FyIh1TdJMZ0h+zZDOOy+FhxGbn+ZyPQEjUeTkU=";
    };

    modelSingle = pkgs.fetchurl {
      name = "depthpro2-s.onnx";
      url = "https://huggingface.co/christianengel/DepthPro2-S-ONNX/resolve/main/onnx/model.onnx";
      hash = "sha256-hihlV45D9bIS8ANAD2HOahjr70Dj/hlhssR+QcwPXy8=";
    };

    modelBase = pkgs.fetchurl {
      name = "depthpro2-b.onnx";
      url = "https://huggingface.co/christianengel/DepthPro2-B-ONNX/resolve/main/onnx/model.onnx";
      hash = "sha256-OgvyUNCrdVxpozQDE7Y7/CaF8zt5CEd+EfCJmBGgnkk=";
    };

    testVideoFile = pkgs.fetchurl {
      name = "flower.webm";
      url = "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.webm";
      hash = "sha256-xvijSJUzlVmKmnO5urFnZDZBB5e86fOY9L4VMdbnbdo=";
    };

    testVideoDir = pkgs.runCommandLocal "dp2-test-videos" {} ''
      mkdir -p "$out"
      ln -s ${testVideoFile} "$out/flower.webm"
    '';

    testVideo = "${testVideoDir}/flower.webm";

    modelDir = pkgs.runCommandLocal "dp2-test-models" {} ''
      mkdir -p "$out"
      ln -s ${modelSingle} "$out/depthpro2-s.onnx"
      ln -s ${modelStream4} "$out/depthpro2-s-stream4.onnx"
      ln -s ${modelBase} "$out/depthpro2-b.onnx"
    '';

    vmPipelineTest = pkgs.testers.runNixOSTest {
      name = "dp2-pipewire-pipeline";

      nodes.machine = {pkgs, ...}: {
        imports = [self.nixosModules.default];

        virtualisation = {
          memorySize = 4096;
          cores = 4;
        };

        users.users.alice = {
          isNormalUser = true;
          uid = 1000;
          linger = true;
          extraGroups = ["audio" "video"];
        };

        services.pipewire = {
          enable = true;
          wireplumber.enable = true;
        };

        services.dp2 = {
          enable = true;
          package = config.packages.dp2;
          inherit modelDir;
          extraArgs = ["--no-auto-download"];
        };

        environment.systemPackages = [
          pkgs.jq
          pkgs.pipewire
        ];
      };

      testScript = ''
        import base64
        import json

        def as_alice(cmd):
            return machine.succeed(
                f"su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; {cmd}'"
            )

        def pipewire_nodes():
            return [
                obj["info"]["props"].get("node.name")
                for obj in json.loads(as_alice("pw-dump"))
                if obj.get("type") == "PipeWire:Interface:Node"
            ]

        machine.wait_for_unit("multi-user.target")
        machine.wait_for_unit("user@1000.service")
        machine.wait_for_file("/run/user/1000/pipewire-0")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")

        with subtest("systemd socket activation starts dp2 on first Varlink call"):
            state = as_alice("systemctl --user is-active dp2.service || true").strip()
            assert state == "inactive", f"expected dp2.service inactive before activation, got {state}"

            idl = as_alice("varlinkctl introspect /run/user/1000/uk.org.orangesquash.dp2 uk.org.orangesquash.dp2")
            assert "method GetStatus" in idl
            assert "method ImportVideo" in idl
            assert "method SetModel" in idl
            assert "method GetPreview" in idl

            state = as_alice("systemctl --user is-active dp2.service").strip()
            assert state == "active", f"expected dp2.service active after socket activation, got {state}"

        with subtest("model catalog exposes multiple Depth Pro 2 ONNX models"):
            models = json.loads(as_alice("dp2 list-models"))
            listed = [(m["id"], m["state"]) for m in models]
            assert listed == [
                ("s", "local"),
                ("s-stream4", "local"),
                ("b", "local"),
                ("b-stream4", "remote"),
            ], f"unexpected model catalog: {models}"

        with subtest("import looping video as PipeWire device and produce real depth map frames"):
            nodes = pipewire_nodes()
            assert "dp2-depth" not in nodes, f"virtual camera exists before any frame: {nodes}"

            imported = json.loads(as_alice("dp2 import-video ${testVideo}"))
            assert imported["name"] == "dp2-video-flower", f"unexpected imported source: {imported}"

            sources = json.loads(as_alice("dp2 list-sources"))
            names = [s["name"] for s in sources]
            assert "dp2-video-flower" in names, f"imported video missing from PipeWire sources: {sources}"

            preview = None
            for _ in range(40):
                raw = json.loads(as_alice("dp2 preview --max-width 160"))
                if raw is not None:
                    preview = raw
                    break
                machine.sleep(1)
            assert preview is not None, "timed out waiting for Depth Pro 2 preview frame"
            assert preview["width"] == 160
            assert preview["height"] == 120
            rgba = base64.b64decode(preview["rgba_base64"])
            assert len(rgba) == 160 * 120 * 4
            assert len(set(rgba)) > 16, "expected non-flat Turbo depth map output"

            nodes = pipewire_nodes()
            assert "dp2-video-flower" in nodes, nodes
            assert "dp2-depth" in nodes, nodes

        with subtest("hot-swap effects and models over Varlink at runtime"):
            as_alice("dp2 set-effect depth-map --colormap grayscale")
            saw_gray = False
            for _ in range(40):
                raw = json.loads(as_alice("dp2 preview --max-width 80"))
                if raw is not None:
                    px = base64.b64decode(raw["rgba_base64"])
                    if all(abs(px[i] - px[i + 1]) <= 1 and abs(px[i + 1] - px[i + 2]) <= 1 for i in range(0, len(px), 4)):
                        saw_gray = True
                        break
                machine.sleep(1)
            assert saw_gray, "did not observe grayscale depth map frame after Varlink hot-swap"

            swapped_model = json.loads(as_alice("dp2 set-model b"))
            assert (swapped_model["model"], swapped_model["result"]) == ("b", "done"), swapped_model

            swapped_stream = json.loads(as_alice("dp2 set-model s-stream4"))
            assert (swapped_stream["model"], swapped_stream["result"]) == ("s-stream4", "done"), swapped_stream

            as_alice("dp2 set-effect passthrough")
            status = json.loads(as_alice("dp2 status"))
            assert status["active_effect"]["id"] == "passthrough"
            assert status["active_model"] == "s-stream4"
            assert status["frames_processed"] >= 2

        with subtest("stopping the camera removes the virtual camera until it starts again"):
            as_alice("dp2 stop")
            status = json.loads(as_alice("dp2 status"))
            assert status["state"] == "stopped", status
            nodes = pipewire_nodes()
            assert "dp2-depth" not in nodes, nodes
            stopped_frames = status["frames_processed"]
            machine.sleep(2)
            assert json.loads(as_alice("dp2 status"))["frames_processed"] == stopped_frames

            as_alice("dp2 start")
            for _ in range(40):
                status = json.loads(as_alice("dp2 status"))
                if status["frames_processed"] > stopped_frames:
                    break
                machine.sleep(1)
            assert status["state"] == "streaming", status
            assert status["frames_processed"] > stopped_frames, status
            assert status["source_name"] == "dp2-video-flower", status
            assert "dp2-depth" in pipewire_nodes()

        with subtest("clean Varlink shutdown keeps socket listening"):
            as_alice("dp2 shutdown")
            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; [ \"$(systemctl --user is-active dp2.service || true)\" = \"inactive\" ]'"
            )
            sock_state = as_alice("systemctl --user is-active dp2.socket").strip()
            assert sock_state == "active"
      '';
    };

    vmGnomeExtensionTest = pkgs.testers.runNixOSTest {
      name = "dp2-gnome-extension";

      nodes.machine = {pkgs, ...}: {
        imports = [self.nixosModules.default];

        virtualisation = {
          memorySize = 6144;
          cores = 4;
          resolution = {
            x = 1280;
            y = 800;
          };
        };

        users.users.alice = {
          isNormalUser = true;
          uid = 1000;
          extraGroups = ["audio" "video" "wheel"];
        };

        services.displayManager.gdm.enable = true;
        services.displayManager.autoLogin = {
          enable = true;
          user = "alice";
        };
        services.desktopManager.gnome.enable = true;

        services.pipewire = {
          enable = true;
          wireplumber.enable = true;
        };

        services.dp2 = {
          enable = true;
          package = config.packages.dp2;
          extensionPackage = config.packages.gnome-shell-extension;
          installGnomeExtension = true;
          inherit modelDir;
          extraArgs = ["--no-auto-download"];
        };

        systemd.user.services."org.gnome.Shell@".serviceConfig.ExecStart = [
          ""
          "${pkgs.gnome-shell}/bin/gnome-shell --unsafe-mode"
        ];

        environment.systemPackages = [
          pkgs.jq
          pkgs.pipewire
        ];
      };

      testScript = ''
        import ast
        import json
        import shlex
        from typing import Any, Callable

        def as_alice(cmd: str) -> str:
            env_cmd = f"export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; {cmd}"
            return machine.succeed(f"su - alice -c {shlex.quote(env_cmd)}")

        def shell_eval(js: str) -> str:
            out = as_alice(
                f"gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval {shlex.quote(js)}"
            ).strip()
            assert out.startswith("(true,"), f"GNOME Shell eval failed: {out}"
            return out

        def shell_json(js: str) -> Any:
            # Shell.Eval returns the JSON encoding of the expression's value,
            # which gdbus prints as a quoted GVariant string with Python-style
            # escapes.
            out = shell_eval(js)
            prefix = "(true, "
            assert out.startswith(prefix) and out.endswith(")"), out
            return json.loads(ast.literal_eval(out[len(prefix) : -1]))

        def wait_until(description: str, check: Callable[[], Any], timeout: int = 120) -> Any:
            for _ in range(timeout):
                value = check()
                if value:
                    return value
                machine.sleep(1)
            raise AssertionError(f"timed out waiting for {description}")

        ${extensionErrorsPython}

        ${extensionStatePython}

        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")

        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval Main.layoutManager._startingUp' | grep -q 'true,..false'"
        )
        machine.send_key("esc")
        since = machine.succeed("date +%s").strip()

        QS = "Main.panel.statusArea.quickSettings"
        TOGGLE = f"{QS}.menu._grid.get_children().find((c) => c.title === 'Depth Camera')"
        INDICATOR = (
            f"{QS}._indicators.get_children()"
            ".find((c) => c.quickSettingsItems && c.quickSettingsItems[0]?.title === 'Depth Camera')"
        )
        EFFECT_ITEMS = f"{TOGGLE}.effects._getMenuItems().filter((i) => i.label && i.label.text)"

        def open_menu() -> None:
            shell_eval(f"{QS}.menu.open(false); {TOGGLE}.menu.open(false); 'ok'")

        def status() -> dict[str, Any]:
            return json.loads(as_alice("dp2 status"))

        def dp2_depth_published() -> bool:
            return '"node.name": "dp2-depth"' in as_alice("pw-dump")

        def varlink(method: str, parameters: dict[str, Any], seconds: int | None = None) -> list[dict[str, Any]]:
            # With `seconds`, the call follows a stream until `timeout` ends it.
            call = (
                "varlinkctl call --json=short"
                + (" --more" if seconds is not None else "")
                + f" /run/user/1000/uk.org.orangesquash.dp2 uk.org.orangesquash.dp2.{method}"
                + f" {shlex.quote(json.dumps(parameters))}"
            )
            if seconds is not None:
                call = f"timeout {seconds} {call} || true"
            return [json.loads(line) for line in as_alice(call).splitlines() if line.startswith("{")]

        with subtest("the Depth Camera toggle appears in Quick Settings without errors"):
            as_alice("gsettings set org.gnome.shell disable-user-extensions false")
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_for_extension_active()
            found = shell_json(f"({{toggle: Boolean({TOGGLE}), checked: {TOGGLE}.checked, indicator: {INDICATOR}.visible}})")
            assert found == {"toggle": True, "checked": False, "indicator": False}, found
            assert_no_extension_errors(since)

        with subtest("opening the menu leaves dp2 stopped"):
            open_menu()
            machine.sleep(3)
            state = as_alice("systemctl --user is-active dp2.service || true").strip()
            assert state == "inactive", f"opening the menu started dp2.service: {state}"

        with subtest("the toggle follows the camera, and the open menu shows the preview"):
            as_alice("dp2 import-video '${testVideo}'")
            wait_until("dp2 to stream", lambda: status()["state"] == "streaming", timeout=60)
            open_menu()
            wait_until("the preview image", lambda: shell_json(f"{TOGGLE}.previewItem.imageActor.visible"), timeout=60)
            shown = shell_json(f"({{checked: {TOGGLE}.checked, indicator: {INDICATOR}.visible}})")
            assert shown == {"checked": True, "indicator": True}, shown
            machine.sleep(1)
            machine.screenshot("gnome-extension-quick-settings")

        with subtest("--no-auto-download locks the download setting"):
            assert varlink("ListModels", {})[0]["downloads"] == "locked"
            machine.fail("su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000; dp2 set-downloads on'")

        with subtest("choosing an effect in the menu changes the daemon's effect"):
            item = f"{EFFECT_ITEMS}.find((i) => i.label.text === 'Background Blur')"
            assert shell_json(f"{item}.sensitive") is True
            shell_eval(f"{item}.activate(null); 'ok'")
            wait_until("Background Blur to be active", lambda: status()["active_effect"]["id"] == "background-blur")
            open_menu()
            wait_until("the toggle's subtitle", lambda: shell_json(f"{TOGGLE}.subtitle") == "Background Blur")
            machine.screenshot("gnome-extension-effect")

        with subtest("clicking the toggle stops and starts the camera"):
            shell_eval(f"{TOGGLE}.emit('clicked', 1); 'ok'")
            wait_until("dp2 to stop", lambda: status()["state"] == "stopped")
            assert not dp2_depth_published(), "dp2-depth is published while the camera is stopped"
            wait_until("the toggle to be unchecked", lambda: shell_json(f"{TOGGLE}.checked") is False)

            # An input preview leases the input, so frames keep arriving while
            # the camera is stopped.
            replies = varlink("WatchPreview", {"stage": "input", "max_width": 64}, seconds=10)
            sequences = {reply["frame"]["sequence"] for reply in replies if reply.get("frame")}
            assert len(sequences) >= 2, replies
            assert not dp2_depth_published(), "dp2-depth is published while only the input is previewed"

            shell_eval(f"{TOGGLE}.emit('clicked', 1); 'ok'")
            wait_until("dp2 to stream", lambda: status()["state"] == "streaming", timeout=60)
            wait_until("dp2-depth to be published", dp2_depth_published)

        with subtest("GNOME Shell logged no errors from the extension"):
            assert_no_extension_errors(since)
      '';
    };
    testHubMode = "/run/dp2-test-hub/mode";

    testHubService = {
      description = "Hugging Face Hub stand-in for the dp2 model tests";
      wantedBy = ["multi-user.target"];
      serviceConfig = {
        # The test writes the mode file as soon as `systemctl start`
        # returns. With `Type=simple` that can happen before systemd has
        # created the runtime directory in the forked child.
        Type = "exec";
        DynamicUser = true;
        RuntimeDirectory = "dp2-test-hub";
        ExecStart = lib.escapeShellArgs [
          (lib.getExe config.packages.dp2-test-hub)
          "--mode-file"
          testHubMode
          "--rate"
          "16777216"
          "--slow-rate"
          "2097152"
          "--file"
          "christianengel/DepthPro2-S-ONNX:onnx/model.onnx=${modelSingle}"
          "--file"
          "christianengel/DepthPro2-S-ONNX:onnx/model_stream4.onnx=${modelStream4}"
          "--file"
          "christianengel/DepthPro2-B-ONNX:onnx/model.onnx=${modelBase}"
        ];
      };
    };

    extensionStatePython = ''
      def extension_state() -> str:
          info = as_alice("gnome-extensions info dp2@orangesquash.org.uk")
          return next(line.split(":", 1)[1].strip() for line in info.splitlines() if "State:" in line)

      def wait_for_extension_active() -> None:
          for _ in range(60):
              if extension_state() == "ACTIVE":
                  return
              machine.sleep(1)
          mode = shell_json("Main.sessionMode.currentMode")
          raise AssertionError(f"the extension is {extension_state()} in session mode {mode}, not ACTIVE")
    '';

    extensionErrorsPython = ''
      def assert_no_extension_errors(since):
          # The journal keeps GLib's domain and level in separate fields, so a
          # message text never starts with "Gjs-CRITICAL" or "Gjs-WARNING".
          # Select warnings and worse by priority instead.
          out = machine.succeed(f"journalctl --since @{since} -o json -p warning _COMM=gnome-shell")
          errors = []
          for line in out.splitlines():
              message = json.loads(line).get("MESSAGE")
              if isinstance(message, str) and ("dp2" in message or "already disposed" in message):
                  errors.append(message)
          assert errors == [], errors
    '';

    vmGnomeModelsTest = pkgs.testers.runNixOSTest {
      name = "dp2-gnome-models";

      nodes.machine = {pkgs, ...}: {
        imports = [self.nixosModules.default];

        virtualisation = {
          memorySize = 6144;
          cores = 4;
          resolution = {
            x = 1280;
            y = 800;
          };
        };

        users.users.alice = {
          isNormalUser = true;
          uid = 1000;
          extraGroups = ["audio" "video" "wheel"];
        };

        services.displayManager.gdm.enable = true;
        services.displayManager.autoLogin = {
          enable = true;
          user = "alice";
        };
        services.desktopManager.gnome.enable = true;

        services.pipewire = {
          enable = true;
          wireplumber.enable = true;
        };

        systemd.services.dp2-test-hub = testHubService;

        services.dp2 = {
          enable = true;
          package = config.packages.dp2;
          extensionPackage = config.packages.gnome-shell-extension;
          installGnomeExtension = true;
          extraArgs = ["--hub-endpoint" "http://127.0.0.1:8088"];
        };

        systemd.user.services."org.gnome.Shell@".serviceConfig.ExecStart = [
          ""
          "${pkgs.gnome-shell}/bin/gnome-shell --unsafe-mode"
        ];

        environment.systemPackages = [pkgs.iproute2 pkgs.pipewire];
      };

      testScript = ''
        import ast
        import json
        import shlex
        from typing import Any, Callable

        QS = "Main.panel.statusArea.quickSettings"
        TOGGLE = f"{QS}.menu._grid.get_children().find((c) => c.title === 'Depth Camera')"
        INDICATOR = (
            f"{QS}._indicators.get_children()"
            ".find((c) => c.quickSettingsItems && c.quickSettingsItems[0]?.title === 'Depth Camera')"
        )
        EFFECT_ITEMS = f"{TOGGLE}.effects._getMenuItems().filter((i) => i.label && i.label.text)"
        SETTINGS = "uk.org.orangesquash.dp2.Settings"


        def as_alice(cmd: str) -> str:
            env_cmd = (
                "export XDG_RUNTIME_DIR=/run/user/1000 "
                "DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; "
                f"{cmd}"
            )
            return machine.succeed(f"su - alice -c {shlex.quote(env_cmd)}")


        def shell_eval(js: str) -> str:
            out = as_alice(
                "gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell "
                f"-m org.gnome.Shell.Eval {shlex.quote(js)}"
            ).strip()
            assert out.startswith("(true,"), f"GNOME Shell eval failed: {out}"
            return out


        def shell_json(js: str) -> Any:
            # Shell.Eval returns the JSON encoding of the expression's value,
            # which gdbus prints as a quoted GVariant string with Python-style
            # escapes.
            out = shell_eval(js)
            prefix = "(true, "
            assert out.startswith(prefix) and out.endswith(")"), out
            return json.loads(ast.literal_eval(out[len(prefix) : -1]))


        def wait_until(description: str, check: Callable[[], Any], timeout: int = 120) -> Any:
            for _ in range(timeout):
                value = check()
                if value:
                    return value
                machine.sleep(1)
            raise AssertionError(f"timed out waiting for {description}")


        def open_menu() -> None:
            shell_eval(f"{QS}.menu.open(false); {TOGGLE}.menu.open(false); 'ok'")


        def close_menu() -> None:
            shell_eval(f"{QS}.menu.close(false); 'ok'")


        def settings_action(name: str, parameter: str | None = None) -> None:
            argument = "[]" if parameter is None else f"[<{parameter}>]"
            as_alice(
                f"gdbus call --session --dest {SETTINGS} --object-path /uk/org/orangesquash/dp2/Settings "
                f"--method org.gtk.Actions.Activate {name} {shlex.quote(argument)} {{}}"
            )


        ${extensionErrorsPython}

        ${extensionStatePython}


        def status() -> dict[str, Any]:
            return json.loads(as_alice("dp2 status"))


        def models() -> dict[str, dict[str, Any]]:
            return {model["id"]: model for model in json.loads(as_alice("dp2 list-models"))}


        def notes() -> list[str]:
            return shell_json("globalThis.dp2Notes")


        def next_note(seen: int) -> str:
            new = wait_until("a notification", lambda: notes()[seen:])
            return new[0]


        def set_hub_mode(mode: str) -> None:
            machine.succeed(f"echo {mode} > ${testHubMode}")


        def accept_queue() -> int:
            for line in machine.succeed("ss -xlH").splitlines():
                if "uk.org.orangesquash.dp2" in line:
                    return int(line.split()[2])
            raise AssertionError("dp2 socket is not listening")


        machine.wait_for_unit("dp2-test-hub.service")
        machine.wait_for_open_port(8088)
        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 "
            "DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; "
            "gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell "
            "-m org.gnome.Shell.Eval Main.layoutManager._startingUp' | grep -q 'true,..false'"
        )
        machine.send_key("esc")
        since = machine.succeed("date +%s").strip()

        with subtest("enable the extension and record its notifications"):
            # GNOME Shell disables user extensions while the screen is
            # locked, and this test runs for longer than the idle delay.
            as_alice("gsettings set org.gnome.desktop.session idle-delay 0")
            as_alice("gsettings set org.gnome.desktop.screensaver lock-enabled false")
            as_alice("gsettings set org.gnome.shell disable-user-extensions false")
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_for_extension_active()
            shell_eval(
                "globalThis.dp2Notes = [];"
                " Main.messageTray.connect('source-added', (_tray, source) =>"
                " source.connect('notification-added', (_source, n) =>"
                " globalThis.dp2Notes.push(n.title + ': ' + n.body))); 'ok'"
            )

        with subtest("the toggle offers the guided setup and nothing downloads at start"):
            # Any Varlink call starts dp2 through socket activation.
            as_alice("dp2 status > /dev/null")
            open_menu()
            wait_until("the guided setup", lambda: shell_json(f"{TOGGLE}.setup.visible"))
            effects = shell_json(f"{EFFECT_ITEMS}.length")
            assert effects == 0, effects
            cached = as_alice("ls -A ~/.cache/dp2/models 2>/dev/null || true").split()
            assert cached == [], cached
            assert not shell_json(f"{INDICATOR}.visible")
            machine.screenshot("gnome-models-setup")

        with subtest("the guided setup downloads Small with Steady Depth and activates it"):
            set_hub_mode("slow")
            shell_eval(f"{TOGGLE}.setup.download.emit('clicked', 1); 'ok'")
            wait_until("the indicator's download ring", lambda: shell_json(f"{INDICATOR}.ring.visible"))
            wait_until("download progress", lambda: shell_json(f"{TOGGLE}.setup.download.label").endswith("%"))
            machine.screenshot("gnome-models-downloading")
            set_hub_mode("normal")
            wait_until(
                "s-stream4 to become active",
                lambda: status()["active_model"] == "s-stream4",
                timeout=300,
            )
            open_menu()
            wait_until("the effect list", lambda: shell_json(f"{EFFECT_ITEMS}.length") > 0)
            assert not shell_json(f"{TOGGLE}.setup.visible")
            assert not shell_json(f"{INDICATOR}.ring.visible")

        with subtest("a download that fails while the menu is closed is notified and badged"):
            close_menu()
            set_hub_mode("corrupt")
            seen = len(notes())
            as_alice("systemd-run --user --unit=dp2-cli-download --collect dp2 download-model b")
            note = next_note(seen)
            assert note.startswith("Model Download Failed: "), note
            assert shell_json(f"{INDICATOR}.badge.visible")
            open_menu()
            wait_until("the badge to clear", lambda: not shell_json(f"{INDICATOR}.badge.visible"))
            assert status()["active_model"] == "s-stream4"
            set_hub_mode("normal")

        with subtest("the settings app follows the daemon and makes requests through its actions"):
            settings_action("show-page", "'models'")
            machine.wait_until_succeeds("pgrep -u alice -f dp2-settings")
            machine.sleep(3)
            machine.screenshot("gnome-models-settings")

            # With the faster file downloaded, turning off Steady Depth
            # switches straight away. Otherwise the app asks before
            # downloading, and a D-Bus action cannot answer that dialog.
            as_alice("dp2 download-model s")
            settings_action("set-steady-depth", "false")
            wait_until("s to become active", lambda: status()["active_model"] == "s", timeout=300)

            settings_action("remove-model", "'s-stream4'")
            wait_until("s-stream4 to be removed", lambda: models()["s-stream4"]["state"] == "remote")

            settings_action("allow-downloads", "false")
            wait_until(
                "the saved download setting",
                lambda: "downloads_allowed = false" in as_alice("cat ~/.config/dp2/settings.toml || true"),
            )
            settings_action("allow-downloads", "true")

        with subtest("a stopped daemon does not accumulate preview connections"):
            open_menu()
            machine.sleep(3)
            pid = as_alice("systemctl --user show -p MainPID --value dp2.service").strip()
            machine.succeed(f"kill -STOP {pid}")
            machine.sleep(5)
            queued = accept_queue()
            machine.succeed(f"kill -CONT {pid}")
            machine.log(f"connections queued while the daemon was stopped: {queued}")
            assert queued <= 1, f"{queued} connections queued while the daemon was stopped"

        with subtest("disabling the extension mid-download leaves the job to the daemon"):
            set_hub_mode("slow")
            as_alice("systemd-run --user --unit=dp2-cli-download-b --collect dp2 download-model b")
            wait_until("the download of b", lambda: shell_json(f"{INDICATOR}.ring.visible"))
            as_alice("gnome-extensions disable dp2@orangesquash.org.uk")
            jobs = json.loads(as_alice("dp2 list-jobs"))
            assert [job["model"] for job in jobs] == ["b"], jobs
            set_hub_mode("normal")
            wait_until("b to be downloaded", lambda: models()["b"]["state"] == "local", timeout=300)
            assert status()["active_model"] == "s"
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_for_extension_active()

        with subtest("GNOME Shell logged no errors from the extension"):
            assert_no_extension_errors(since)
      '';
    };

    demoViewerScript = pkgs.writeScript "dp2-demo-viewer.py" ''
      #!${pkgs.python3.withPackages (p: [p.pygobject3])}/bin/python3
      import gi
      gi.require_version("Gtk", "4.0")
      gi.require_version("Adw", "1")
      gi.require_version("Gdk", "4.0")
      gi.require_version("Gst", "1.0")
      from gi.repository import Adw, Gdk, GLib, Gst, Gtk

      Gst.init(None)

      class ViewerApp(Adw.Application):
          def __init__(self):
              super().__init__(application_id="uk.org.orangesquash.dp2.DemoViewer")
              self._pipeline = None
              self._picture = None

          def do_activate(self):
              Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
              win = Adw.ApplicationWindow(application=self)
              win.set_title("Depth Pro 2 Virtual Camera")
              win.set_default_size(680, 540)

              header = Adw.HeaderBar()
              title = Adw.WindowTitle(
                  title="Depth Pro 2 Virtual Camera",
                  subtitle="Live PipeWire feed · dp2-depth",
              )
              header.set_title_widget(title)

              self._picture = Gtk.Picture()
              self._picture.set_can_shrink(True)
              self._picture.set_hexpand(True)
              self._picture.set_vexpand(True)

              toolbar = Adw.ToolbarView()
              toolbar.add_top_bar(header)
              toolbar.set_content(self._picture)
              win.set_content(toolbar)
              win.present()

              self._pipeline = Gst.parse_launch(
                  "pipewiresrc target-object=dp2-depth do-timestamp=true ! "
                  "videoconvert ! video/x-raw,format=RGBA ! "
                  "appsink name=sink emit-signals=true drop=true max-buffers=1 sync=false"
              )
              sink = self._pipeline.get_by_name("sink")
              sink.connect("new-sample", self._on_sample)
              self._pipeline.set_state(Gst.State.PLAYING)

          def _on_sample(self, sink):
              sample = sink.emit("pull-sample")
              if not sample:
                  return Gst.FlowReturn.OK
              buf = sample.get_buffer()
              caps = sample.get_caps().get_structure(0)
              width = caps.get_int("width").value
              height = caps.get_int("height").value
              ok, mapinfo = buf.map(Gst.MapFlags.READ)
              if ok:
                  data = bytes(mapinfo.data)
                  buf.unmap(mapinfo)
                  GLib.idle_add(self._set_frame, data, width, height)
              return Gst.FlowReturn.OK

          def _set_frame(self, data, width, height):
              tex = Gdk.MemoryTexture.new(
                  width,
                  height,
                  Gdk.MemoryFormat.R8G8B8A8,
                  GLib.Bytes.new(data),
                  width * 4,
              )
              self._picture.set_paintable(tex)
              return False

      ViewerApp().run(None)
    '';

    demoViewer = pkgs.stdenvNoCC.mkDerivation {
      name = "dp2-demo-viewer";
      dontUnpack = true;
      nativeBuildInputs = [
        pkgs.wrapGAppsHook4
        pkgs.gobject-introspection
      ];
      buildInputs = [
        pkgs.gtk4
        pkgs.libadwaita
        pkgs.gst_all_1.gstreamer
        pkgs.gst_all_1.gst-plugins-base
        pkgs.gst_all_1.gst-plugins-good
        pkgs.pipewire
      ];
      installPhase = ''
        install -Dm755 ${demoViewerScript} "$out/bin/dp2-demo-viewer"
      '';
    };

    demoRecorderScript = pkgs.writeScript "dp2-demo-recorder.py" ''
      #!${pkgs.python3.withPackages (p: [p.pygobject3])}/bin/python3
      import pathlib
      import signal
      import sys
      import gi
      gi.require_version("Gio", "2.0")
      gi.require_version("GLib", "2.0")
      from gi.repository import Gio, GLib

      stem = sys.argv[1]
      ready_file = pathlib.Path(sys.argv[2])
      bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
      proxy = Gio.DBusProxy.new_sync(
          bus,
          Gio.DBusProxyFlags.NONE,
          None,
          "org.gnome.Shell.Screencast",
          "/org/gnome/Shell/Screencast",
          "org.gnome.Shell.Screencast",
          None,
      )
      ok, out_path = proxy.call_sync(
          "Screencast",
          GLib.Variant(
              "(sa{sv})",
              (
                  stem,
                  {
                      "framerate": GLib.Variant("i", 60),
                      "draw-cursor": GLib.Variant("b", False),
                  },
              ),
          ),
          Gio.DBusCallFlags.NONE,
          30000,
          None,
      ).unpack()
      if not ok:
          raise RuntimeError("org.gnome.Shell.Screencast refused to start")

      ready_file.write_text(out_path + "\n", encoding="utf-8")
      loop = GLib.MainLoop()

      def on_stop():
          try:
              proxy.call_sync(
                  "StopScreencast",
                  None,
                  Gio.DBusCallFlags.NONE,
                  30000,
                  None,
              )
          finally:
              loop.quit()
          return GLib.SOURCE_REMOVE

      GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, on_stop)
      GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, on_stop)
      loop.run()
    '';

    demoRecorder = pkgs.stdenvNoCC.mkDerivation {
      name = "dp2-demo-recorder";
      dontUnpack = true;
      nativeBuildInputs = [
        pkgs.wrapGAppsNoGuiHook
        pkgs.gobject-introspection
      ];
      buildInputs = [pkgs.glib];
      installPhase = ''
        install -Dm755 ${demoRecorderScript} "$out/bin/dp2-demo-recorder"
      '';
    };

    demoCaptureRaw = pkgs.testers.runNixOSTest {
      name = "dp2-gnome-demo-capture";

      nodes.machine = {pkgs, ...}: {
        imports = [self.nixosModules.default];

        virtualisation = {
          memorySize = 6144;
          cores = 4;
          resolution = {
            x = 1280;
            y = 800;
          };
        };

        users.users.alice = {
          isNormalUser = true;
          uid = 1000;
          extraGroups = ["audio" "video" "wheel"];
        };

        services.displayManager.gdm.enable = true;
        services.displayManager.autoLogin = {
          enable = true;
          user = "alice";
        };
        services.desktopManager.gnome.enable = true;

        services.pipewire = {
          enable = true;
          wireplumber.enable = true;
        };

        services.dp2 = {
          enable = true;
          package = config.packages.dp2;
          extensionPackage = config.packages.gnome-shell-extension;
          installGnomeExtension = true;
          inherit modelDir;
          extraArgs = ["--hub-endpoint" "http://127.0.0.1:8088"];
        };

        # Downloads are enabled, as in a normal installation, so the model menu
        # shows models that are not downloaded yet.
        systemd.services.dp2-test-hub = testHubService;

        systemd.user.services."org.gnome.Shell@".serviceConfig.ExecStart = [
          ""
          "${pkgs.gnome-shell}/bin/gnome-shell --unsafe-mode"
        ];

        environment.systemPackages = [
          demoRecorder
          demoViewer
          pkgs.gst_all_1.gstreamer
          pkgs.gst_all_1.gst-plugins-base
          pkgs.gst_all_1.gst-plugins-good
          pkgs.gst_all_1.gst-plugins-bad
          pkgs.gtk4
          pkgs.jq
          pkgs.libadwaita
          pkgs.pipewire
        ];
      };

      testScript = ''
        import json
        import shlex

        def as_alice(cmd):
            env_cmd = (
                "export XDG_RUNTIME_DIR=/run/user/1000 "
                "DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus "
                "WAYLAND_DISPLAY=wayland-0; "
                f"{cmd}"
            )
            return machine.succeed(f"su - alice -c {shlex.quote(env_cmd)}")

        def shell_eval(js):
            out = as_alice(
                f"gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval {shlex.quote(js)}"
            ).strip()
            assert out.startswith("(true,"), f"GNOME Shell eval failed: {out}"
            return out

        def frame_count():
            return int(json.loads(as_alice("dp2 status"))["frames_processed"])

        def wait_new_frames(delta=2):
            start = frame_count()
            for _ in range(45):
                if frame_count() >= start + delta:
                    break
                machine.sleep(1)
            machine.sleep(1)

        QS = "Main.panel.statusArea.quickSettings"
        TOGGLE = f"{QS}.menu._grid.get_children().find((c) => c.title === 'Depth Camera')"

        def open_menu():
            shell_eval(f"{QS}.menu.open(false); {TOGGLE}.menu.open(false); 'ok'")

        def switch_effect(effect_id, parameters=None, settle=2):
            params = " ".join(
                f"--param {shlex.quote(key)}={shlex.quote(value)}"
                for key, value in (parameters or {}).items()
            )
            if effect_id == "passthrough":
                as_alice("dp2 set-effect passthrough")
            else:
                as_alice(f"dp2 set-effect custom {shlex.quote(effect_id)} {params}")
            machine.wait_until_succeeds(
                f"su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; dp2 status' | grep -q '\"id\":\"{effect_id}\"'",
                timeout=30,
            )
            wait_new_frames(settle)
            machine.sleep(1)

        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")

        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval Main.layoutManager._startingUp' | grep -q 'true,..false'"
        )
        machine.send_key("esc")

        as_alice("gsettings set org.gnome.shell disable-user-extensions false")
        as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; gnome-extensions info dp2@orangesquash.org.uk' | grep -q 'State: ACTIVE'"
        )

        # Importing a looping video starts dp2 through socket activation.
        as_alice("dp2 import-video '${testVideo}'")
        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; [ \"$(systemctl --user is-active dp2.service)\" = \"active\" ]'"
        )
        open_menu()
        wait_new_frames(2)

        # Launch native Adwaita PipeWire virtual camera viewer window on the left of the desktop.
        as_alice(
            "systemd-run --user --unit=dp2-demo-viewer --collect "
            "--setenv=WAYLAND_DISPLAY=wayland-0 "
            "--setenv=GSK_RENDERER=cairo "
            "dp2-demo-viewer"
        )
        for _ in range(30):
            found = shell_eval(
                "Boolean(global.get_window_actors().map(a => a.meta_window).find(w => w.get_title() === 'Depth Pro 2 Virtual Camera'))"
            )
            if "true" in found.split(",", 1)[1]:
                break
            machine.sleep(1)
        else:
            raise AssertionError("dp2-demo-viewer window did not appear in GNOME Shell")
        machine.sleep(2)
        shell_eval("let w = global.get_window_actors().map(a => a.meta_window).find(w => w.get_title() === 'Depth Pro 2 Virtual Camera'); if (w) w.move_frame(false, 48, 96); 'ok'")
        open_menu()
        wait_new_frames(2)
        machine.sleep(1)

        # Start native 60fps GNOME Shell Wayland compositor screencast.
        as_alice(
            "systemd-run --user --unit=dp2-demo-recorder --collect "
            "--setenv=WAYLAND_DISPLAY=wayland-0 "
            "dp2-demo-recorder /tmp/dp2-screencast /tmp/dp2-recorder-ready"
        )
        machine.wait_for_file("/tmp/dp2-recorder-ready")
        recorded_path = machine.succeed("cat /tmp/dp2-recorder-ready").strip()

        # 1. Depth Map (Turbo) and grouped menus
        machine.screenshot("gnome-effect-depth-map")
        machine.sleep(2)

        open_menu()
        machine.sleep(2)
        machine.screenshot("gnome-effects-menu")
        shell_eval(f"{QS}.menu.close(false); 'ok'")

        as_alice(
            "gdbus call --session --dest uk.org.orangesquash.dp2.Settings "
            "--object-path /uk/org/orangesquash/dp2/Settings "
            "--method org.gtk.Actions.Activate show-page \"[<'models'>]\" {}"
        )
        machine.sleep(4)
        machine.screenshot("gnome-models-menu")
        as_alice(
            "gdbus call --session --dest uk.org.orangesquash.dp2.Settings "
            "--object-path /uk/org/orangesquash/dp2/Settings "
            "--method org.gtk.Actions.Activate show-page \"[<'effects'>]\" {}"
        )
        machine.sleep(3)
        machine.screenshot("gnome-settings-effects")
        machine.succeed("pkill -u alice -f dp2-settings || true")
        open_menu()
        machine.sleep(1)

        # 2. Background Blur
        switch_effect("background-blur", {"blur_radius": "16"})
        machine.screenshot("gnome-effect-background-blur")

        # 3. Portrait Bokeh (Depth of Field)
        switch_effect("depth-of-field", {"blur_radius": "16"})
        machine.screenshot("gnome-effect-portrait-bokeh")

        # 4. Virtual Background (Sunset gradient)
        switch_effect("background-replace", {"background": "gradient"})
        machine.screenshot("gnome-effect-virtual-background")

        # 5. Colour Pop (Monochrome background)
        switch_effect("colour-pop", {"style": "monochrome"})
        machine.screenshot("gnome-effect-colour-pop")

        # 6. Atmospheric Fog (Golden Hour)
        switch_effect("depth-fog", {"tint": "golden", "density": "heavy"})
        machine.screenshot("gnome-effect-atmospheric-fog")

        # 7. Lidar Contours (Lidar Dark)
        switch_effect("depth-contours", {"style": "lidar", "spacing": "medium"})
        machine.screenshot("gnome-effect-lidar-contours")

        # 8. Depth Relighting (Neon)
        switch_effect("depth-relight", {"preset": "neon"})
        machine.screenshot("gnome-effect-depth-relighting")

        # 9. 3D Anaglyph (Strong red-cyan stereo)
        switch_effect("anaglyph-3d", {"strength": "strong"})
        machine.screenshot("gnome-effect-anaglyph-3d")

        # 10. Split View (original left, depth map right)
        switch_effect("split-view", {"colormap": "turbo"})
        machine.screenshot("gnome-effect-split-view")

        # 11. Passthrough (original feed)
        switch_effect("passthrough")
        machine.screenshot("gnome-effect-passthrough")
        machine.sleep(2)

        # Stop screencast cleanly and export the recorded video into $out.
        as_alice("systemctl --user stop dp2-demo-recorder")
        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; [ \"$(systemctl --user is-active dp2-demo-recorder || true)\" = \"inactive\" ]'",
            timeout=30,
        )
        machine.copy_from_machine(recorded_path)
      '';
    };

    demoCapture =
      pkgs.runCommand "dp2-gnome-demo-assets" {
        nativeBuildInputs = [pkgs.ffmpeg-headless];
      } ''
        mkdir -p "$out"
        cp ${demoCaptureRaw}/gnome-*.png "$out/"

        raw_video="$(find ${demoCaptureRaw} -maxdepth 1 -type f \( -name 'dp2-screencast.*' \) | head -n 1)"
        test -n "$raw_video"

        ffmpeg -y -i "$raw_video" \
          -vf "scale=800:-1:flags=lanczos" \
          -c:v libwebp \
          -lossless 0 \
          -compression_level 6 \
          -q:v 52 \
          -loop 0 \
          -fps_mode passthrough \
          "$out/gnome-demo.webp"
      '';
  in {
    checks = lib.optionalAttrs isLinux {
      vm-pipeline = vmPipelineTest;
      vm-gnome-extension = vmGnomeExtensionTest;
      vm-gnome-models = vmGnomeModelsTest;
    };

    packages = lib.optionalAttrs isLinux {
      demo-capture = demoCapture;
    };
  };
}
