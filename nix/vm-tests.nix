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
        import json
        import shlex

        def as_alice(cmd):
            env_cmd = f"export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; {cmd}"
            return machine.succeed(f"su - alice -c {shlex.quote(env_cmd)}")

        def shell_eval(js):
            out = as_alice(
                f"gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval {shlex.quote(js)}"
            ).strip()
            assert out.startswith("(true,"), f"GNOME Shell eval failed: {out}"
            return out

        ${extensionErrorsPython}

        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")

        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval Main.layoutManager._startingUp' | grep -q 'true,..false'"
        )
        machine.send_key("esc")
        since = machine.succeed("date +%s").strip()

        with subtest("enable dp2 GNOME Shell extension without errors"):
            as_alice("gsettings set org.gnome.shell disable-user-extensions false")
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; gnome-extensions info dp2@orangesquash.org.uk' | grep -q 'State: ACTIVE'"
            )
            indicator = shell_eval("Boolean(Main.panel.statusArea['dp2-camera'])")
            assert indicator == "(true, 'true')", indicator
            assert_no_extension_errors(since)

        with subtest("opening the menu leaves dp2 stopped, and importing a video starts it"):
            shell_eval("Main.panel.statusArea['dp2-camera'].menu.open(false); 'ok'")
            machine.sleep(3)
            state = as_alice("systemctl --user is-active dp2.service || true").strip()
            assert state == "inactive", f"opening the menu started dp2.service: {state}"

            shell_eval("Main.panel.statusArea['dp2-camera'].importVideoPath('${testVideo}'); 'ok'")
            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; [ \"$(systemctl --user is-active dp2.service)\" = \"active\" ]'"
            )

            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; gdbus call --session -d org.gnome.Shell -o /org/gnome/Shell -m org.gnome.Shell.Eval \"Main.panel.statusArea[\\\"dp2-camera\\\"].lastPreviewSeq > 0\"' | grep -q 'true,..true'",
                timeout=60,
            )
            machine.sleep(1)
            shell_eval("Main.panel.statusArea['dp2-camera'].effectMenu.menu.open(false); 'ok'")
            machine.sleep(1)
            machine.screenshot("gnome-extension-effects-open")
            shell_eval("Main.panel.statusArea['dp2-camera'].sourceMenu.menu.open(false); 'ok'")
            machine.sleep(1)
            machine.screenshot("gnome-extension-sources-open")
            shell_eval("Main.panel.statusArea['dp2-camera'].sourceMenu.menu.close(false); 'ok'")

            shell_eval("Main.panel.statusArea['dp2-camera'].selectEffect('depth-map', {colormap: 'viridis'}); 'ok'")
            machine.sleep(3)
            machine.screenshot("gnome-extension-viridis")

            status = json.loads(as_alice("dp2 status"))
            assert status["active_effect"]["colormap"] == "viridis"
            assert status["source_name"] == "dp2-video-flower"

        with subtest("the Virtual Camera switch stops and starts the camera"):
            switch = "Main.panel.statusArea['dp2-camera'].menu._getMenuItems().find((i) => i.label && i.label.text === 'Virtual Camera')"
            shell_eval("Main.panel.statusArea['dp2-camera'].menu.open(false); 'ok'")

            shell_eval(f"{switch}.toggle(); 'ok'")
            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000; dp2 status' | jq -e '.state == \"stopped\"'"
            )
            assert '"node.name": "dp2-depth"' not in as_alice("pw-dump"), "dp2-depth is published while the camera is stopped"
            off = shell_eval(f"{switch}.state")
            assert off == "(true, 'false')", off

            shell_eval(f"{switch}.toggle(); 'ok'")
            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000; dp2 status' | jq -e '.state == \"streaming\"'",
                timeout=60,
            )
            machine.wait_until_succeeds(
                "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000; pw-dump' | grep -q '\"node.name\": \"dp2-depth\"'"
            )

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

        INDICATOR = "Main.panel.statusArea['dp2-camera']"
        MODEL_ITEMS = f"{INDICATOR}.modelMenu.menu._getMenuItems().filter((i) => i.label && i.label.text)"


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


        def model_labels() -> list[str]:
            return shell_json(f"{MODEL_ITEMS}.map((i) => i.label.text)")


        def activate_model_item(prefix: str) -> None:
            # `activate` runs the handler of an insensitive item too, so check
            # first that a user could click it.
            item = f"{MODEL_ITEMS}.find((i) => i.label.text.startsWith({json.dumps(prefix)}))"
            assert shell_json(f"{item}.sensitive"), f"{prefix} is not sensitive"
            shell_eval(f"{item}.activate(null); 'ok'")


        ${extensionErrorsPython}


        def status() -> dict[str, Any]:
            return json.loads(as_alice("dp2 status"))


        def notes() -> list[str]:
            return shell_json("globalThis.dp2Notes")


        def next_note(seen: int) -> str:
            new = wait_until("a notification", lambda: notes()[seen:])
            return new[0]


        def set_hub_mode(mode: str) -> None:
            machine.succeed(f"echo {mode} > ${testHubMode}")


        def pipewire_nodes() -> list[str]:
            return [
                obj["info"]["props"].get("node.name")
                for obj in json.loads(as_alice("pw-dump"))
                if obj.get("type") == "PipeWire:Interface:Node"
            ]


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
            as_alice("gsettings set org.gnome.shell disable-user-extensions false")
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_until(
                "the extension to be active",
                lambda: "State: ACTIVE" in as_alice("gnome-extensions info dp2@orangesquash.org.uk"),
            )
            shell_eval(
                "import('resource:///org/gnome/shell/ui/messageTray.js').then((tray) => {"
                " globalThis.dp2Notes = [];"
                " tray.getSystemSource().connect('notification-added', (_source, n) =>"
                " globalThis.dp2Notes.push(n.title + ': ' + n.body.split(String.fromCharCode(10)).join(' | ')));"
                " }); 'ok'"
            )
            wait_until("the notification recorder", lambda: shell_json("Array.isArray(globalThis.dp2Notes)"))

        with subtest("models that need a download are marked and nothing downloads at start"):
            # Any Varlink call starts dp2 through socket activation.
            as_alice("dp2 status > /dev/null")
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            labels = wait_until("the model menu", lambda: model_labels())
            assert labels == [
                "Small (24M) · Download",
                "Small · Streaming (24M) · Download",
                "Base (97M) · Download",
                "Base · Streaming (97M) · Download",
                "Refresh Models",
            ], labels
            cached = as_alice("ls -A ~/.cache/dp2/models 2>/dev/null || true").split()
            assert cached == [], cached

        with subtest("the virtual camera stays off until a model is loaded"):
            shell_eval(f"{INDICATOR}.importVideoPath('${testVideo}'); 'ok'")
            wait_until(
                "frames from the imported video to be dropped",
                lambda: status()["frames_dropped"] > 0,
            )
            current = status()
            assert current["active_model"] is None, current
            assert current["state"] == "waiting_for_model", current
            assert current["frames_processed"] == 0, current
            nodes = pipewire_nodes()
            assert "dp2-depth" not in nodes, nodes
            effects = dict(
                shell_json(
                    f"{INDICATOR}.effectMenu.menu._getMenuItems()"
                    ".filter((i) => i.label && i.label.text).map((i) => [i.label.text, i.sensitive])"
                )
            )
            assert effects == {name: name == "Passthrough" for name in effects}, effects

        with subtest("selecting a model shows its download progress and activates it"):
            set_hub_mode("slow")
            activate_model_item("Small (24M)")
            wait_until(
                "download progress in the menu",
                lambda: any(
                    label.startswith("Small (24M) · ") and label.endswith("%")
                    for label in model_labels()
                ),
            )
            machine.screenshot("gnome-models-downloading")
            set_hub_mode("normal")
            wait_until("model s to become active", lambda: status()["active_model"] == "s", timeout=300)
            wait_until("the menu to show s as local", lambda: model_labels()[0] == "Small (24M)")
            wait_until("published frames", lambda: status()["frames_processed"] > 0)
            assert "dp2-depth" in pipewire_nodes()

        with subtest("refreshing an unchanged model reports that it is up to date"):
            seen = len(notes())
            activate_model_item("Refresh Models")
            note = next_note(seen)
            assert note == "Depth Pro 2 Camera: All cached models are up to date.", note

        with subtest("a corrupted download is rejected and reported"):
            set_hub_mode("corrupt")
            seen = len(notes())
            activate_model_item("Small · Streaming (24M)")
            note = next_note(seen)
            assert "checksum mismatch for model 's-stream4'" in note, note
            wait_until(
                "the menu to mark the failed download",
                lambda: model_labels()[1] == "Small · Streaming (24M) · Download Failed",
            )
            assert status()["active_model"] == "s"

        with subtest("an offline refresh keeps the cached model"):
            set_hub_mode("offline")
            seen = len(notes())
            activate_model_item("Refresh Models")
            note = next_note(seen)
            assert "1 kept the cached copy" in note, note
            set_hub_mode("normal")
            assert_no_extension_errors(since)

        with subtest("a stopped daemon does not accumulate preview connections"):
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            machine.sleep(3)
            pid = as_alice("systemctl --user show -p MainPID --value dp2.service").strip()
            machine.succeed(f"kill -STOP {pid}")
            machine.sleep(5)
            queued = accept_queue()
            machine.succeed(f"kill -CONT {pid}")
            machine.log(f"connections queued while the daemon was stopped: {queued}")
            assert queued <= 1, f"{queued} connections queued while the daemon was stopped"

        with subtest("an open menu shows and cancels a job started from the command line"):
            set_hub_mode("slow")
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            as_alice("systemd-run --user --unit=dp2-cli-set-model --collect dp2 set-model b")
            wait_until(
                "download progress in the open menu",
                lambda: any(
                    label.startswith("Base (97M) · ") and label.endswith("%")
                    for label in model_labels()
                ),
            )
            assert "Cancel Base (97M)" in model_labels(), model_labels()
            since = machine.succeed("date +%s").strip()
            activate_model_item("Cancel Base (97M)")
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            wait_until(
                "the cancelled download to leave the menu",
                lambda: "Base (97M) · Download" in model_labels(),
            )
            assert json.loads(as_alice("dp2 list-jobs")) == []
            assert status()["active_model"] == "s"
            set_hub_mode("normal")

        with subtest("disabling the extension mid-download leaves the job to the daemon"):
            set_hub_mode("slow")
            activate_model_item("Small · Streaming (24M)")
            wait_until(
                "download progress in the menu",
                lambda: any(label.endswith("%") for label in model_labels()),
            )
            as_alice("gnome-extensions disable dp2@orangesquash.org.uk")
            jobs = json.loads(as_alice("dp2 list-jobs"))
            assert [job["model"] for job in jobs] == ["s-stream4"], jobs
            wait_until(
                "model s-stream4 to become active",
                lambda: status()["active_model"] == "s-stream4",
                timeout=300,
            )
            assert_no_extension_errors(since)

        with subtest("the menu removes a downloaded model and a partial download"):
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_until(
                "the extension to be active",
                lambda: "State: ACTIVE" in as_alice("gnome-extensions info dp2@orangesquash.org.uk"),
            )
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            models = {m["id"]: m for m in json.loads(as_alice("dp2 list-models"))}
            removable = {id: m["removable"] for id, m in models.items()}
            # s is downloaded and inactive. The cancelled download of b left a
            # partial file.
            assert removable == {id: id in ("s", "b") for id in removable}, models
            wait_until(
                "the remove items",
                lambda: {"Remove Small (24M) Download", "Remove Base (97M) Download"}
                <= set(model_labels()),
            )
            activate_model_item("Remove Small (24M) Download")
            activate_model_item("Remove Base (97M) Download")
            wait_until(
                "the removed models to leave the cache",
                lambda: not any(
                    name == "depthpro2-s.onnx" or name.startswith(".tmp-b@")
                    for name in as_alice("ls -A ~/.cache/dp2/models").split()
                ),
            )
            models = {m["id"]: m for m in json.loads(as_alice("dp2 list-models"))}
            assert (models["s"]["state"], models["b"]["removable"]) == ("remote", False), models
            wait_until(
                "the menu to drop the remove items",
                lambda: not any(label.startswith("Remove ") for label in model_labels()),
            )

        with subtest("a download that fails while the indicator is gone is reported when it returns"):
            # GNOME Shell disables an extension without an unlock-dialog
            # session mode when the screen locks, and enables it again on
            # unlock. Disabling and enabling it here takes the same path.
            set_hub_mode("slow")
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            wait_until("the model menu", lambda: "Small (24M) · Download" in model_labels())
            seen = len(notes())
            activate_model_item("Small (24M)")
            wait_until(
                "download progress in the menu",
                lambda: any(
                    label.startswith("Small (24M) · ") and label.endswith("%")
                    for label in model_labels()
                ),
            )
            as_alice("gnome-extensions disable dp2@orangesquash.org.uk")
            machine.succeed("systemctl stop dp2-test-hub.service")
            wait_until("the download to fail", lambda: json.loads(as_alice("dp2 list-jobs")) == [])
            machine.succeed("systemctl start dp2-test-hub.service")
            machine.wait_for_open_port(8088)
            set_hub_mode("normal")

            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_until(
                "the extension to be active",
                lambda: "State: ACTIVE" in as_alice("gnome-extensions info dp2@orangesquash.org.uk"),
            )
            shell_eval(f"{INDICATOR}.menu.open(false); 'ok'")
            note = next_note(seen)
            assert note.startswith("Depth Pro 2 Camera: request to http://127.0.0.1:8088/"), note
            wait_until(
                "the menu to mark the failed download",
                lambda: "Small (24M) · Download Failed" in model_labels(),
            )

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
            shell_eval("Main.panel.statusArea['dp2-camera'].pollPreviewOnce(); 'ok'")
            machine.sleep(1)

        def switch_effect(effect_id, extra=None, settle=2):
            payload = json.dumps(extra or {})
            shell_eval(
                f"Main.panel.statusArea['dp2-camera'].selectEffect({json.dumps(effect_id)}, {payload}); 'ok'"
            )
            machine.wait_until_succeeds(
                f"su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; dp2 status' | grep -q '\"id\":\"{effect_id}\"'",
                timeout=30,
            )
            wait_new_frames(settle)
            shell_eval("Main.panel.statusArea['dp2-camera'].refresh(); 'ok'")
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
        shell_eval("Main.panel.statusArea['dp2-camera'].importVideoPath('${testVideo}'); 'ok'")
        machine.wait_until_succeeds(
            "su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus; [ \"$(systemctl --user is-active dp2.service)\" = \"active\" ]'"
        )
        shell_eval("Main.panel.statusArea['dp2-camera'].menu.open(false); 'ok'")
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
        shell_eval("Main.panel.statusArea['dp2-camera'].menu.open(false); 'ok'")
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

        shell_eval("Main.panel.statusArea['dp2-camera'].effectMenu.menu.open(true); 'ok'")
        machine.sleep(2)
        machine.screenshot("gnome-effects-menu")

        shell_eval("Main.panel.statusArea['dp2-camera'].modelMenu.menu.open(true); 'ok'")
        machine.sleep(2)
        machine.screenshot("gnome-models-menu")
        shell_eval("Main.panel.statusArea['dp2-camera'].modelMenu.menu.close(true); 'ok'")
        machine.sleep(1)

        # 2. Background Blur
        switch_effect("background-blur", {"parameters": {"blur_radius": "16"}})
        machine.screenshot("gnome-effect-background-blur")

        # 3. Portrait Bokeh (Depth of Field)
        switch_effect("depth-of-field", {"parameters": {"blur_radius": "16"}})
        machine.screenshot("gnome-effect-portrait-bokeh")

        # 4. Virtual Background (Sunset gradient)
        switch_effect("background-replace", {"parameters": {"background": "gradient"}})
        machine.screenshot("gnome-effect-virtual-background")

        # 5. Colour Pop (Monochrome background)
        switch_effect("colour-pop", {"parameters": {"style": "monochrome"}})
        machine.screenshot("gnome-effect-colour-pop")

        # 6. Atmospheric Fog (Golden Hour)
        switch_effect("depth-fog", {"parameters": {"tint": "golden", "density": "heavy"}})
        machine.screenshot("gnome-effect-atmospheric-fog")

        # 7. Lidar Contours (Lidar Dark)
        switch_effect("depth-contours", {"parameters": {"style": "lidar", "spacing": "medium"}})
        machine.screenshot("gnome-effect-lidar-contours")

        # 8. Depth Relighting (Neon)
        switch_effect("depth-relight", {"parameters": {"preset": "neon"}})
        machine.screenshot("gnome-effect-depth-relighting")

        # 9. 3D Anaglyph (Strong red-cyan stereo)
        switch_effect("anaglyph-3d", {"parameters": {"strength": "strong"}})
        machine.screenshot("gnome-effect-anaglyph-3d")

        # 10. Split View (original left, depth map right)
        switch_effect("split-view", {"parameters": {"colormap": "turbo"}})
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
