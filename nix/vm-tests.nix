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

    modelSingle = config.dp2.testModels.small;
    modelStream4 = config.dp2.testModels.smallStream4;
    modelBase = config.dp2.testModels.base;

    testVideoDir = pkgs.runCommandLocal "dp2-test-videos" {} ''
      mkdir -p "$out"
      ln -s ${config.dp2.testVideo} "$out/flower.webm"
    '';

    testVideo = "${testVideoDir}/flower.webm";

    dp2Await = pkgs.writers.writePython3Bin "dp2-await" {
      flakeIgnore = ["E501"];
    } (builtins.readFile ./dp2-await.py);

    # Records three frames from the virtual camera as RGBA, as a consumer that
    # maps memory does.
    dp2Consume = pkgs.writeShellScriptBin "dp2-consume" ''
      export GST_PLUGIN_SYSTEM_PATH_1_0=${lib.makeSearchPath "lib/gstreamer-1.0" [
        pkgs.gst_all_1.gstreamer.out
        pkgs.gst_all_1.gst-plugins-base
        pkgs.pipewire
      ]}
      output=$1
      shift
      exec ${pkgs.gst_all_1.gstreamer.bin}/bin/gst-launch-1.0 -q \
        pipewiresrc num-buffers=3 "$@" ! \
        videoconvert ! video/x-raw,format=RGBA ! filesink location="$output"
    '';

    shellAwait = let
      python = pkgs.python3.withPackages (ps: [ps.pygobject3]);
      typelibs = lib.makeSearchPath "lib/girepository-1.0" [
        pkgs.at-spi2-core
        pkgs.glib.out
        pkgs.gobject-introspection
      ];
    in
      pkgs.writeShellScriptBin "shell-await" ''
        export GI_TYPELIB_PATH=${typelibs}
        exec ${python}/bin/python3 ${./shell-await.py} "$@"
      '';

    modelDir = pkgs.runCommandLocal "dp2-test-models" {} ''
      mkdir -p "$out"
      ln -s ${modelSingle} "$out/depthpro2-s.onnx"
      ln -s ${modelStream4} "$out/depthpro2-s-stream4.onnx"
      ln -s ${modelBase} "$out/depthpro2-b.onnx"
    '';

    vmCameraSeatTest = pkgs.testers.runNixOSTest {
      name = "dp2-pipewire-camera-seat";
      globalTimeout = 180;

      defaults = {config, ...}: {
        imports = [self.nixosModules.default];
        boot.extraModulePackages = [config.boot.kernelPackages.v4l2loopback];
        boot.kernelModules = ["v4l2loopback"];
        boot.extraModprobeConfig = "options v4l2loopback devices=1 card_label=dp2-pipewire-seat";

        users.users.alice = {
          isNormalUser = true;
          uid = 1000;
          linger = true;
          extraGroups = ["video"];
        };

        services.pipewire = {
          enable = true;
          wireplumber.enable = true;
        };
        services.dp2 = {
          enable = true;
          installSettings = false;
          extraArgs = ["--no-auto-download" "--standby-after" "never" "--release-model-after" "never"];
        };
        systemd.user.services.dp2.wantedBy = ["default.target"];
        environment.systemPackages = [dp2Await];
      };

      nodes.protected = {};
      nodes.headless.services.dp2.allowCamerasWithoutActiveSeat = true;

      testScript = ''
        import json
        import shlex
        from typing import Any
        from test_driver.machine import QemuMachine

        def as_alice(node: QemuMachine, cmd: str) -> str:
            return node.succeed("su - alice -c " + shlex.quote("export XDG_RUNTIME_DIR=/run/user/1000; " + cmd))

        def await_dp2(node: QemuMachine, *args: str) -> Any:
            return json.loads(as_alice(node, "dp2-await " + shlex.join(args)))

        start_all()
        for node in (protected, headless):
            node.wait_for_unit("user@1000.service")
            node.wait_for_file("/dev/video0")
            node.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")
            node.wait_for_unit("dp2.service", "alice")
            node.wait_for_unit("wireplumber.service", "alice")
            sessions = json.loads(node.succeed("loginctl list-sessions --json=short"))
            assert not any(session["user"] == "alice" and session["seat"] for session in sessions), sessions

        with subtest("a lingering user sees why camera discovery is unavailable"):
            await_dp2(protected, "status", 'status.get("camera_discovery_issue") == "no_active_seat"')
            assert json.loads(as_alice(protected, "dp2 list-sources")) == []

        with subtest("opting out exposes a camera without an active seat"):
            sources = await_dp2(headless, "sources", "len(sources) > 0")
            assert [(s["description"].startswith("dp2-pipewire-seat"), s["is_imported_video"]) for s in sources] == [
                (True, False)
            ], sources
            await_dp2(headless, "status", 'status.get("camera_discovery_issue") is None')
      '';
    };

    startupGate = pkgs.writeShellScript "dp2-lifecycle-startup" ''
      if [ -p "$XDG_RUNTIME_DIR/dp2-lifecycle-release" ]; then
        echo entered > "$XDG_RUNTIME_DIR/dp2-lifecycle-entered"
        read -r release < "$XDG_RUNTIME_DIR/dp2-lifecycle-release"
      fi
    '';

    blockingOrt = pkgs.runCommandCC "dp2-lifecycle-ort" {} ''
      mkdir -p "$out"
      cat > wait.c <<'EOF'
      #include <stdio.h>
      #include <unistd.h>

      __attribute__((constructor))
      static void wait_in_load(void) {
          FILE *entered = fopen("/run/user/1000/dp2-lifecycle-load", "w");
          if (entered == NULL)
              _exit(1);
          fprintf(entered, "%ld\n", (long)getpid());
          fclose(entered);
          for (;;)
              pause();
      }
      EOF
      "$CC" -shared -fPIC wait.c -o "$out/libonnxruntime.so"
    '';

    vmPipelineTest = pkgs.testers.runNixOSTest {
      name = "dp2-pipewire-pipeline";
      globalTimeout = 600;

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
          childMemoryMax = "infinity";
          inferenceMemoryMax = "2G";
          variantWorkerMemoryMax = "16G";
          executionProvider = "cpu";
          extraArgs = ["--no-auto-download" "--standby-after" "never" "--release-model-after" "never"];
        };

        systemd.user.services.dp2.serviceConfig.ExecStartPre = [(toString startupGate)];

        environment.systemPackages = [
          dp2Await
          dp2Consume
          pkgs.jq
          pkgs.pipewire
        ];
      };

      testScript = ''
        import base64
        import json
        import shlex

        def as_alice(cmd):
            env = "export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
            return machine.succeed("su - alice -c " + shlex.quote(f"{env}; {cmd}"))

        def dp2_await(*args):
            command = "export XDG_RUNTIME_DIR=/run/user/1000; dp2-await " + shlex.join(args)
            return json.loads(machine.succeed("su - alice -c " + shlex.quote(command)))

        def pipewire_nodes():
            return [
                obj["info"]["props"].get("node.name")
                for obj in json.loads(as_alice("pw-dump"))
                if obj.get("type") == "PipeWire:Interface:Node"
            ]

        def inference_scope():
            scopes = json.loads(
                as_alice("systemctl --user list-units --type=scope --state=active -o json 'dp2-infer-*'")
            )
            assert len(scopes) == 1, scopes
            return scopes[0]["unit"]

        def check_shutdown_during_load(child):
            daemon = int(as_alice("systemctl --user show -p MainPID --value dp2.service"))
            scope = f"dp2-infer-{child}.scope"
            as_alice(f"systemctl --user is-active {scope}")
            assert as_alice(f"systemctl --user show -p MemoryMax --value {scope}").strip() == str(2 * 1024**3)
            child_slice = as_alice(f"systemctl --user show -p Slice --value {scope}").strip()

            as_alice("systemctl --user kill --kill-whom=main --signal=SIGTERM dp2.service")
            machine.succeed(f"timeout 5 dp2-await exit {daemon}")
            assert as_alice("systemctl --user show -p Result --value dp2.service").strip() == "success"
            machine.succeed(f"test ! -e /proc/{child}")
            as_alice(f"! systemctl --user is-active {scope} {child_slice}")
            assert not json.loads(
                as_alice("systemctl --user list-units --type=scope --state=active -o json 'dp2-infer-*'")
            )
            log = as_alice("journalctl --user -u dp2.service -o cat")
            assert "the daemon exceeded its shutdown deadline" not in log, log

        def watch_dp2(name, *args):
            path = f"/run/user/1000/dp2-watch-{name}"
            command = "dp2-await " + shlex.join([*args, "--ready-file", f"{path}.ready"])
            command += f" > {path}.tmp && mv {path}.tmp {path}.json"
            as_alice(f"systemd-run --user --collect bash -c {shlex.quote(command)}")
            machine.wait_for_file(f"{path}.ready")
            return f"{path}.json"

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

            detached = json.loads(as_alice("dp2 import-video --no-select ${testVideo}"))
            assert detached["name"] == "dp2-video-flower", detached
            dp2_await("sources", 'any(source["name"] == "dp2-video-flower" for source in sources)')
            assert dp2_await("status")["source_name"] is None

            as_alice("dp2 remove-video dp2-video-flower")
            dp2_await("sources", 'all(source["name"] != "dp2-video-flower" for source in sources)')

            imported = json.loads(as_alice("dp2 import-video ${testVideo}"))
            assert imported["name"] == "dp2-video-flower", f"unexpected imported source: {imported}"

            dp2_await("status", 'status["source_name"] == "dp2-video-flower"')
            # Frames have no known depth until the first depth map finishes.
            dp2_await("status", 'status["last_inference_ms"] is not None')

            preview = dp2_await("preview", "--max-width", "160")
            assert preview["width"] == 160
            assert preview["height"] == 120
            rgba = base64.b64decode(preview["rgba_base64"])
            metadata = {key: value for key, value in preview.items() if key != "rgba_base64"}
            assert len(rgba) == 160 * 120 * 4, (len(rgba), metadata)
            assert len(set(rgba)) > 16, "expected non-flat Turbo depth map output"

            nodes = pipewire_nodes()
            assert "dp2-video-flower" in nodes, nodes
            assert "dp2-depth" in nodes, nodes

        with subtest("the module passes the common and specific limits to the daemon"):
            exec_start = as_alice("systemctl --user show -p ExecStart --value dp2.service")
            args = shlex.split(exec_start.split("argv[]=", 1)[1].split(" ; ", 1)[0])
            flags = ("--child-memory-max", "--inference-memory-max", "--variant-worker-memory-max")
            assert tuple(args[args.index(flag) + 1] for flag in flags) == ("infinity", "2G", "16G"), args

        with subtest("the inference process runs in a scope of its own"):
            scope = inference_scope()
            shown = as_alice(f"systemctl --user show -p Slice -p OOMPolicy -p CollectMode -p MemoryMax {scope}")
            daemon_slice = as_alice("systemctl --user show -p Slice --value dp2.service").strip()
            properties = dict(line.split("=", 1) for line in shown.split())
            child_slice = properties.pop("Slice")
            assert child_slice.startswith(daemon_slice.removesuffix(".slice") + "-"), child_slice
            daemon_group = as_alice("systemctl --user show -p ControlGroup --value app-dp2.slice").strip()
            assert daemon_group.endswith(f"/{daemon_slice}"), daemon_group
            quota, period = map(int, machine.succeed(f"cat /sys/fs/cgroup{daemon_group}/cpu.max").split())
            assert quota == period * 4, (quota, period)
            assert properties == {
                "OOMPolicy": "continue",
                "CollectMode": "inactive-or-failed",
                "MemoryMax": str(2 * 1024**3),
            }, properties

        with subtest("the inference child exceeds its memory limit and depth resumes"):
            daemon_pid = as_alice("systemctl --user show -p MainPID --value dp2.service").strip()
            old_scope = inference_scope()
            old_pid = old_scope.removeprefix("dp2-infer-").removesuffix(".scope")
            group = as_alice(f"systemctl --user show -p ControlGroup --value {old_scope}").strip()
            memory_max = shlex.quote(f"/sys/fs/cgroup{group}/memory.max")
            failure_path = watch_dp2("failure", "status", 'bool(status["frame_error"])')
            restart_path = watch_dp2(
                "restart", "models",
                'any(job["kind"] == "restart_model" and job["model"] == "s" for job in models["jobs"])',
            )

            # The VM harness panics on cgroup OOMs by default.
            machine.succeed("sysctl -w vm.panic_on_oom=1")
            assert int(machine.succeed(f"cat {memory_max}")) == 2 * 1024**3
            # A blocking write forces reclaim even if inference reuses its buffers.
            machine.succeed(f"echo {1024**2} > {memory_max}")
            machine.succeed(f"dp2-await exit {old_pid}")
            machine.wait_for_file(failure_path)
            machine.wait_for_file(restart_path)
            machine.succeed("journalctl --sync")
            log = as_alice("journalctl --user -u dp2.service --no-pager -o cat")
            oom_pids = {
                fields["pid"]
                for line in log.splitlines()
                if line.startswith("{")
                if (fields := json.loads(line).get("fields", {})).get("oom_killed")
            }
            assert oom_pids == {int(old_pid)}, oom_pids
            failure = json.loads(machine.succeed(f"cat {failure_path}"))
            restart = json.loads(machine.succeed(f"cat {restart_path}"))
            jobs = [(job["kind"], job["model"], job["state"]) for job in restart["jobs"]]
            assert jobs == [("restart_model", "s", "running")], restart
            recovered = dp2_await(
                "status",
                f'status["frame_error"] is None and status["frames_processed"] > {failure["frames_processed"]}',
            )
            assert recovered["last_inference_ms"] > 0, recovered
            assert recovered["depth_age_ms"] is not None, recovered
            new_scope = inference_scope()
            assert new_scope != old_scope, new_scope
            assert as_alice(f"systemctl --user show -p MemoryMax --value {new_scope}").strip() == str(2 * 1024**3)
            assert as_alice("systemctl --user show -p MainPID --value dp2.service").strip() == daemon_pid

        with subtest("a consumer that maps memory receives the virtual camera's frames"):
            as_alice("dp2-consume /tmp/dp2-frames.rgba target-object=dp2-depth")
            frames = machine.succeed("base64 -w0 /tmp/dp2-frames.rgba")
            data = base64.b64decode(frames)
            assert len(data) > 0 and len(data) % 3 == 0, len(data)
            assert len(set(data)) > 16, "expected varied frames from the virtual camera"
            log = as_alice("journalctl --user -u dp2.service --no-pager")
            for failure in ("could not allocate an output buffer", "failed to encode a frame"):
                assert failure not in log, failure

        with subtest("dp2 advertises video streams and consumers can target the camera by serial"):
            nodes = [
                obj["info"]["props"]
                for obj in json.loads(as_alice("pw-dump"))
                if obj.get("type") == "PipeWire:Interface:Node"
            ]
            capture = next(node for node in nodes if node.get("media.name") == "dp2-capture")
            output = next(node for node in nodes if node.get("node.name") == "dp2-depth")
            keys = ("media.type", "media.category", "media.role")
            assert [tuple(node.get(key) for key in keys) for node in (capture, output)] == [
                ("Video", "Capture", "Camera"),
                ("Video", "Source", "Camera"),
            ]
            serial = int(output["object.serial"])
            props = "props,media.type=Video,media.category=Capture,media.role=Camera"
            as_alice(f'dp2-consume /dev/null target-object={serial} stream-properties="{props}"')

        with subtest("hot-swap effects and models over Varlink at runtime"):
            as_alice("dp2 set-effect depth-map --colormap grayscale")
            dp2_await(
                "preview",
                "--max-width",
                "80",
                "all(abs(r - g) <= 1 and abs(g - b) <= 1 for r, g, b, _ in pixels(frame))",
            )
            # The child finishes each depth map after the pipeline has read
            # later frames, so the map in use always describes an earlier one.
            dp2_await("status", '(status["depth_age_ms"] or 0) > 0')

            swapped_model = json.loads(as_alice("dp2 set-model b"))
            assert (swapped_model["model"], swapped_model["result"]) == ("b", "done"), swapped_model

            swapped_stream = json.loads(as_alice("dp2 set-model s-stream4"))
            assert (swapped_stream["model"], swapped_stream["result"]) == ("s-stream4", "done"), swapped_stream

            assert json.loads(as_alice("dp2 status"))["motion_compensation"] is True
            as_alice("dp2 set-motion-compensation off")
            dp2_await("status", 'status["motion_compensation"] is False')
            as_alice("dp2 set-motion-compensation on")
            dp2_await("status", 'status["motion_compensation"] is True')

            as_alice("dp2 set-release-model-after 600")
            dp2_await("status", 'status["release_model_after_seconds"] == 600')
            as_alice("dp2 set-release-model-after never")
            dp2_await("status", 'status["release_model_after_seconds"] is None')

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

            as_alice("dp2 start")
            status = dp2_await(
                "status",
                f'status["state"] == "streaming" and status["frames_processed"] > {stopped_frames}',
            )
            assert status["source_name"] == "dp2-video-flower", status
            assert "dp2-depth" in pipewire_nodes()

        with subtest("clean Varlink shutdown keeps socket listening"):
            pid = as_alice("systemctl --user show -p MainPID --value dp2.service").strip()
            as_alice("dp2 shutdown")
            machine.succeed(f"dp2-await exit {pid}")
            sock_state = as_alice("systemctl --user is-active dp2.socket").strip()
            assert sock_state == "active"
            as_alice("timeout 5 dp2-await node dp2-depth --absent")
            as_alice("timeout 5 dp2-await node dp2-video-flower --absent")

        with subtest("the service reports readiness when it can answer Varlink"):
            as_alice('mkfifo "$XDG_RUNTIME_DIR/dp2-lifecycle-entered" "$XDG_RUNTIME_DIR/dp2-lifecycle-release"')
            as_alice("systemctl --user start --no-block dp2.service")
            as_alice('timeout 10 cat "$XDG_RUNTIME_DIR/dp2-lifecycle-entered"')
            state = as_alice("systemctl --user show -p ActiveState --value dp2.service").strip()
            assert state == "activating", state

            as_alice('echo release > "$XDG_RUNTIME_DIR/dp2-lifecycle-release"')
            as_alice("timeout 10 systemctl --user start dp2.service")
            assert as_alice("systemctl --user is-active dp2.service").strip() == "active"
            json.loads(as_alice("timeout 5 dp2 status"))
            as_alice('rm "$XDG_RUNTIME_DIR/dp2-lifecycle-entered" "$XDG_RUNTIME_DIR/dp2-lifecycle-release"')
            as_alice("systemctl --user stop dp2.service")

        with subtest("SIGTERM stops the service during model load and reaps the inference child"):
            as_alice('mkfifo "$XDG_RUNTIME_DIR/dp2-lifecycle-load"')
            as_alice("systemctl --user set-environment ORT_DYLIB_PATH=${blockingOrt}/libonnxruntime.so")
            as_alice("timeout 10 systemctl --user start dp2.service")
            # The daemon loads its model when a frame first needs depth.
            # Selecting the model again loads it at once.
            model = json.loads(as_alice("dp2 status"))["active_model"]
            as_alice(f"systemd-run --user --collect dp2 set-model {model}")
            child = int(as_alice('timeout 30 cat "$XDG_RUNTIME_DIR/dp2-lifecycle-load"'))
            check_shutdown_during_load(child)

        with subtest("SIGTERM stops the replacement after an out-of-memory kill"):
            ort = "/run/user/1000/dp2-lifecycle-ort.so"
            as_alice(f"ln -s ${pkgs.onnxruntime}/lib/libonnxruntime.so {ort}")
            as_alice(f"systemctl --user set-environment ORT_DYLIB_PATH={ort}")
            as_alice("timeout 10 systemctl --user start dp2.service")
            # The daemon starts with the effect that was active before, which
            # an earlier subtest left as passthrough. A child starts only
            # while an effect needs depth: the model loads for the video's
            # first frame, and the status then reports its accelerator.
            as_alice("dp2 set-effect depth-map")
            as_alice("dp2 import-video ${testVideo}")
            dp2_await("status", 'status["accelerator"] is not None')
            scope = inference_scope()
            group = as_alice(f"systemctl --user show -p ControlGroup --value {scope}").strip()
            memory_max = shlex.quote(f"/sys/fs/cgroup{group}/memory.max")
            as_alice(f"ln -sfn ${blockingOrt}/libonnxruntime.so {ort}")
            machine.succeed(f"echo {1024**2} > {memory_max}")

            child = int(as_alice('timeout 30 cat "$XDG_RUNTIME_DIR/dp2-lifecycle-load"'))
            assert scope != f"dp2-infer-{child}.scope"
            check_shutdown_during_load(child)
      '';
    };

    previewVideo =
      pkgs.runCommand "dp2-preview-colour.webm" {
        nativeBuildInputs = [pkgs.ffmpeg-headless];
      } ''
        ffmpeg -loglevel error -f lavfi -i color=c=0x2060c0:s=640x360:r=30:d=4 \
          -c:v libvpx-vp9 -threads 2 -pix_fmt yuv420p -f webm "$out"
      '';

    vmGnomeExtensionTest = pkgs.testers.runNixOSTest {
      name = "dp2-gnome-extension";
      globalTimeout = 600;
      extraPythonPackages = ps: [ps.pillow];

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
          extraArgs = ["--no-auto-download" "--gpu" "any" "--effect" "passthrough" "--standby-after" "never" "--release-model-after" "never"];
        };

        # Lavapipe can export DMA-BUFs through udmabuf. Deny access in
        # this VM so the preview stream negotiates shared memory.
        services.udev.extraRules = ''
          KERNEL=="udmabuf", TAG-="uaccess", MODE:="0000"
        '';
        systemd.user.services.dp2.environment.VK_DRIVER_FILES = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.${pkgs.stdenv.hostPlatform.uname.processor}.json";

        systemd.user.services."org.gnome.Shell@".serviceConfig.ExecStart = [
          ""
          "${pkgs.gnome-shell}/bin/gnome-shell --unsafe-mode"
        ];

        environment.systemPackages = [
          dp2Await
          shellAwait
          pkgs.iproute2
          pkgs.jq
          pkgs.pipewire
        ];
      };

      testScript = ''
        import ast
        import base64
        import gzip
        import io
        import json
        import shlex
        from typing import Any

        from PIL import Image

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

        ${awaitPython}

        ${extensionErrorsPython}

        ${extensionStatePython}

        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")
        leave_startup_overview()
        since = machine.succeed("date +%s").strip()

        QS = "Main.panel.statusArea.quickSettings"
        TOGGLE = f"{QS}.menu._grid.get_children().find((c) => c.title === 'Depth Camera')"
        INDICATOR = (
            f"{QS}._indicators.get_children()"
            ".find((c) => c.quickSettingsItems && c.quickSettingsItems[0]?.title === 'Depth Camera')"
        )
        EFFECT_ITEMS = f"{TOGGLE}.effects._getMenuItems().filter((i) => i.label && i.label.text)"
        MENU_BUTTON = "Open Depth Camera menu"

        def open_menu() -> None:
            shell_eval(f"{QS}.menu.open(false); {TOGGLE}.menu.open(false); 'ok'")
            shell_await("object", "Depth Camera Settings", "--has", "showing")

        def status() -> dict[str, Any]:
            return json.loads(as_alice("dp2 status"))

        def dp2_depth_published() -> bool:
            return '"node.name": "dp2-depth"' in as_alice("pw-dump")

        def varlink(method: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
            call = (
                "varlinkctl call --json=short"
                + f" /run/user/1000/uk.org.orangesquash.dp2 uk.org.orangesquash.dp2.{method}"
                + f" {shlex.quote(json.dumps(parameters))}"
            )
            return [json.loads(line) for line in as_alice(call).splitlines() if line.startswith("{")]

        with subtest("the Depth Camera toggle appears in Quick Settings without errors"):
            as_alice("gsettings set org.gnome.shell disable-user-extensions false")
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_for_extension_active()
            assert shell_json(f"Boolean({TOGGLE})")
            assert_no_extension_errors(since)

        with subtest("the extension starts dp2 through its socket"):
            # Nothing else has connected. A daemon that has never run starts
            # with the camera on and no input, which the toggle shows.
            shell_await("object", MENU_BUTTON, "--has", "checked")
            assert as_alice("systemctl --user is-active dp2.service").strip() == "active"
            assert not shell_json(f"{INDICATOR}.visible")

        with subtest("the toggle follows the camera, and the open menu shows the preview"):
            as_alice("test ! -w /dev/udmabuf")
            as_alice("dp2 import-video '${previewVideo}'")
            dp2_await("status", 'status["state"] == "streaming"')
            shell_await("object", MENU_BUTTON, "--has", "checked")
            open_menu()
            shell_await("object", "Camera preview", "--has", "showing")
            shown = shell_json(f"({{checked: {TOGGLE}.checked, indicator: {INDICATOR}.visible}})")
            assert shown == {"checked": True, "indicator": True}, shown
            machine.screenshot("gnome-extension-quick-settings")

        with subtest("the Shell renders the output preview from a memfd"):
            actor = f"{TOGGLE}.previewItem.imageActor"
            # The VM test driver can truncate a full preview on the command channel.
            compressed = as_alice(
                "set -o pipefail; dp2-await preview --stage output --max-width 640"
                " | gzip -c | base64 -w0"
            )
            expected = json.loads(gzip.decompress(base64.b64decode(compressed)))
            texture = f"{actor}.content.get_texture()"
            stream_size = [expected["width"], expected["height"]]

            # The menu shows byte previews until the first native frame arrives.
            def shows_native_frame(_last_attempt):
                return shell_json(f"[{texture}.get_width(), {texture}.get_height()]") == stream_size

            retry(shows_native_frame)

            shell_eval(
                "(() => {"
                f"const [x, y] = {actor}.get_transformed_position();"
                f"const [width, height] = {actor}.get_transformed_size();"
                f"const scale = Math.min(width / {expected['width']}, height / {expected['height']});"
                f"const contentWidth = scale * {expected['width']};"
                f"const contentHeight = scale * {expected['height']};"
                "const left = x + (width - contentWidth) / 2;"
                "const top = y + (height - contentHeight) / 2;"
                "const file = Gio.File.new_for_path('/run/user/1000/dp2-preview.png.part');"
                "const stream = file.replace(null, false, Gio.FileCreateFlags.NONE, null);"
                "const shot = new Shell.Screenshot();"
                "shot.screenshot_area(Math.ceil(left) + 2, Math.ceil(top) + 2, "
                "Math.floor(contentWidth) - 4, Math.floor(contentHeight) - 4, stream, (obj, result) => {"
                "obj.screenshot_area_finish(result);"
                "stream.close(null);"
                "file.move(Gio.File.new_for_path('/run/user/1000/dp2-preview.png'), Gio.FileCopyFlags.NONE, null, null);"
                "});"
                "return true;"
                "})()"
            )
            machine.wait_for_file("/run/user/1000/dp2-preview.png")
            png = base64.b64decode(machine.succeed("base64 -w0 /run/user/1000/dp2-preview.png"))
            actual = Image.open(io.BytesIO(png)).convert("RGB")
            rgba = base64.b64decode(expected["rgba_base64"])
            frame = Image.frombytes("RGBA", (expected["width"], expected["height"]), rgba).convert("RGB")
            pixels = frame.tobytes()
            colour = pixels[:3]
            assert pixels == colour * (frame.width * frame.height), "the byte preview is not a solid colour"
            expected_crop = colour * (actual.width * actual.height)
            error = max(abs(a - b) for a, b in zip(actual.tobytes(), expected_crop, strict=True))
            assert error <= 2, (actual.getextrema(), tuple(colour), error)

            shell_eval(f"{TOGGLE}.menu.close(false); 'ok'")
            machine.wait_until_succeeds(
                "journalctl -b _UID=1000 -o cat | "
                "grep -E 'Preview closed: 0 DMA-BUF frames, 0 EGL imports, [1-9][0-9]* memfd uploads'"
            )

        with subtest("--no-auto-download locks the download setting"):
            assert varlink("ListModels", {})[0]["downloads"] == "locked"
            machine.fail("su - alice -c 'export XDG_RUNTIME_DIR=/run/user/1000; dp2 set-downloads on'")

        with subtest("choosing an effect in the menu changes the daemon's effect"):
            item = f"{EFFECT_ITEMS}.find((i) => i.label.text === 'Background Blur')"
            assert shell_json(f"{item}.sensitive") is True
            shell_eval(f"{item}.activate(null); 'ok'")
            dp2_await("status", 'status["active_effect"]["id"] == "background-blur"')
            open_menu()
            shell_await("object", "Background Blur", "--near", MENU_BUTTON)
            machine.screenshot("gnome-extension-effect")

        with subtest("clicking the toggle stops and starts the camera"):
            shell_eval(f"{TOGGLE}.emit('clicked', 1); 'ok'")
            dp2_await("status", 'status["state"] == "stopped"')
            assert not dp2_depth_published(), "dp2-depth is published while the camera is stopped"
            shell_await("object", MENU_BUTTON, "--lacks", "checked")

            # An input preview leases the input, so frames keep arriving while
            # the camera is stopped.
            dp2_await("preview", "--stage", "input", "--max-width", "64", "--frames", "2")
            assert not dp2_depth_published(), "dp2-depth is published while only the input is previewed"

            shell_eval(f"{TOGGLE}.emit('clicked', 1); 'ok'")
            dp2_await("status", 'status["state"] == "streaming"')
            wait_for_node("dp2-depth")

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
      def wait_for_extension_active() -> None:
          shell_await("extension", "dp2@orangesquash.org.uk")
    '';

    # Waits that block until dp2, PipeWire or GNOME Shell reports a change.
    # The test script defines as_alice and shell_eval first.
    awaitPython = ''
      def shell_await(*args: str) -> None:
          as_alice("shell-await " + shlex.join(args))

      def dp2_await(*args: str) -> Any:
          return json.loads(as_alice("dp2-await " + shlex.join(args)))

      def wait_for_node(name: str, absent: bool = False) -> None:
          as_alice("dp2-await node " + shlex.join([name, *(["--absent"] if absent else [])]))

      def leave_startup_overview() -> None:
          # GNOME Shell opens the overview as it starts. A hide request during
          # the opening animation takes effect when the animation ends.
          shell_await("object", "Overview", "--has", "showing")
          shell_eval("Main.overview.hide(); 'ok'")
          shell_await("object", "Overview", "--lacks", "showing")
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
      globalTimeout = 1200;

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
          extraArgs = ["--hub-endpoint" "http://127.0.0.1:8088" "--standby-after" "never" "--release-model-after" "never"];
        };

        systemd.user.services."org.gnome.Shell@".serviceConfig.ExecStart = [
          ""
          "${pkgs.gnome-shell}/bin/gnome-shell --unsafe-mode"
        ];

        environment.systemPackages = [
          dp2Await
          shellAwait
          pkgs.iproute2
          pkgs.pipewire
        ];
      };

      testScript = ''
        import ast
        import json
        import shlex
        from typing import Any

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


        ${awaitPython}


        def open_menu() -> None:
            shell_eval(f"{QS}.menu.open(false); {TOGGLE}.menu.open(false); 'ok'")
            shell_await("object", "Depth Camera Settings", "--has", "showing")


        def close_menu() -> None:
            shell_eval(f"{QS}.menu.close(false); 'ok'")
            shell_await("object", "Depth Camera Settings", "--lacks", "showing")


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


        def model_state(model: str) -> str:
            return f'next(m for m in models["models"] if m["id"] == "{model}")["state"]'


        def set_hub_mode(mode: str) -> None:
            machine.succeed(f"echo {mode} > ${testHubMode}")


        machine.wait_for_unit("dp2-test-hub.service")
        machine.wait_for_open_port(8088)
        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        leave_startup_overview()
        since = machine.succeed("date +%s").strip()

        with subtest("enable the extension"):
            # GNOME Shell disables user extensions while the screen is
            # locked, and this test runs for longer than the idle delay.
            as_alice("gsettings set org.gnome.desktop.session idle-delay 0")
            as_alice("gsettings set org.gnome.desktop.screensaver lock-enabled false")
            as_alice("gsettings set org.gnome.shell disable-user-extensions false")
            as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
            wait_for_extension_active()

        with subtest("the toggle offers the guided setup and nothing downloads at start"):
            # Any Varlink call starts dp2 through socket activation.
            as_alice("dp2 status > /dev/null")
            open_menu()
            shell_await("object", "Set Up Depth Effects", "--has", "showing")
            effects = shell_json(f"{EFFECT_ITEMS}.length")
            assert effects == 0, effects
            cached = as_alice("ls -A ~/.cache/dp2/models 2>/dev/null || true").split()
            assert cached == [], cached
            assert not shell_json(f"{INDICATOR}.visible")
            machine.screenshot("gnome-models-setup")

        with subtest("the guided setup downloads Small with Steady Depth and activates it"):
            set_hub_mode("slow")
            shell_eval(f"{TOGGLE}.setup.download.emit('clicked', 1); 'ok'")
            shell_await("object", "Downloading a model", "--has", "showing")
            shell_await("object", ".*%", "--regex", "--has", "showing")
            machine.screenshot("gnome-models-downloading")
            set_hub_mode("normal")
            dp2_await("status", 'status["active_model"] == "s-stream4"')
            open_menu()
            shell_await("object", "Background Blur", "--has", "showing")
            assert not shell_json(f"{TOGGLE}.setup.visible")
            assert not shell_json(f"{INDICATOR}.ring.visible")

        with subtest("a download that fails while the menu is closed is notified and badged"):
            close_menu()
            set_hub_mode("corrupt")
            as_alice("systemd-run --user --unit=dp2-cli-download --collect dp2 download-model b")
            # The message list keeps the notification after its banner hides.
            shell_await("object", "Model Download Failed")
            shell_await("object", "A model download failed", "--has", "showing")
            open_menu()
            shell_await("object", "A model download failed", "--lacks", "showing")
            assert status()["active_model"] == "s-stream4"
            set_hub_mode("normal")

        with subtest("the settings app follows the daemon and makes requests through its actions"):
            settings_action("show-page", "'models'")
            shell_await("object", "Allow Model Downloads", "--application", "dp2-settings", "--has", "showing")
            machine.screenshot("gnome-models-settings")

            # With the faster file downloaded, turning off Steady Depth
            # switches straight away. Otherwise the app asks before
            # downloading, and a D-Bus action cannot answer that dialog.
            as_alice("dp2 download-model s")
            settings_action("set-steady-depth", "false")
            dp2_await("status", 'status["active_model"] == "s"')

            settings_action("remove-model", "'s-stream4'")
            dp2_await("models", f'{model_state("s-stream4")} == "remote"')

            # dp2 saves the setting before it reports the new policy.
            settings_action("allow-downloads", "false")
            dp2_await("models", 'models["downloads"] == "off"')
            saved = as_alice("cat ~/.config/dp2/settings.toml")
            assert "downloads_allowed = false" in saved, saved
            settings_action("allow-downloads", "true")

        with subtest("disabling the extension mid-download leaves the job to the daemon"):
            set_hub_mode("slow")
            as_alice("systemd-run --user --unit=dp2-cli-download-b --collect dp2 download-model b")
            shell_await("object", "Downloading a model", "--has", "showing")
            as_alice("gnome-extensions disable dp2@orangesquash.org.uk")
            jobs = json.loads(as_alice("dp2 list-jobs"))
            assert [job["model"] for job in jobs] == ["b"], jobs
            set_hub_mode("normal")
            dp2_await("models", f'{model_state("b")} == "local"')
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
              win.set_default_size(800, 650)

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
      framerate = int(sys.argv[3])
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
                      "framerate": GLib.Variant("i", framerate),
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

    # The capture VM has no GPU, and its CPU estimates depth a few times a
    # second. The capture therefore runs slowed down: the camera's video, GNOME
    # Shell's animations and the script's pauses all take `demoSlowdown` times
    # as long, so depth is ready for every frame, and `demoCapture` then plays
    # the recording `demoSlowdown` times faster.
    demoSlowdown = 24;
    demoFramerate = 30;

    # The Quick Settings menu with every effect is 1188 pixels tall.
    demoResolution = {
      x = 1280;
      y = 1200;
    };

    demoVideo =
      pkgs.runCommand "dp2-demo-video.webm" {
        nativeBuildInputs = [pkgs.ffmpeg-headless];
      } ''
        ffmpeg -loglevel error -itsscale ${toString demoSlowdown} -i ${testVideo} \
          -an -c:v copy "$out"
      '';

    demoCaptureRaw = pkgs.testers.runNixOSTest {
      name = "dp2-gnome-demo-capture";
      globalTimeout = 3600;

      nodes.machine = {pkgs, ...}: {
        imports = [self.nixosModules.default];

        virtualisation = {
          memorySize = 6144;
          cores = 4;
          resolution = demoResolution;
          # The display's preferred mode comes from QEMU's VGA device. A
          # `-global` for the device would stop QEMU from creating it.
          qemu.options = [
            "-device VGA,xres=${toString demoResolution.x},yres=${toString demoResolution.y}"
          ];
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
          extraArgs = ["--hub-endpoint" "http://127.0.0.1:8088" "--standby-after" "never" "--release-model-after" "never"];
        };

        # Downloads are enabled, as in a normal installation, so the model menu
        # shows models that are not downloaded yet.
        systemd.services.dp2-test-hub = testHubService;

        systemd.user.services."org.gnome.Shell@".serviceConfig.ExecStart = [
          ""
          "${pkgs.gnome-shell}/bin/gnome-shell --unsafe-mode"
        ];

        environment.systemPackages = [
          dp2Await
          shellAwait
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

        ${awaitPython}

        def wait_new_frames(delta=2):
            start = int(json.loads(as_alice("dp2 status"))["frames_processed"])
            dp2_await("status", f'status["frames_processed"] >= {start + delta}')

        QS = "Main.panel.statusArea.quickSettings"
        TOGGLE = f"{QS}.menu._grid.get_children().find((c) => c.title === 'Depth Camera')"

        def open_menu():
            shell_eval(f"{QS}.menu.open(false); {TOGGLE}.menu.open(false); 'ok'")
            shell_await("object", "Depth Camera Settings", "--has", "showing")

        # Passthrough is the only effect of the demo that uses no depth.
        depth_expected = True

        def assert_depth_keeps_up():
            status = dp2_await("status", 'status["depth_fps"] is not None')
            print(
                f"depth: {status['depth_fps']:.2f} of {status['current_fps']:.2f} frames per second, "
                f"{status['last_inference_ms']} ms for the last estimate, "
                f"{status['depth_age_ms']} ms old",
                flush=True,
            )
            # The interfaces show their warning below 0.6. The frame rate is a
            # smoothed value that one early frame raises for a moment, so a
            # stricter limit here fails captures that show no warning.
            assert status["depth_fps"] >= 0.6 * status["current_fps"], status
            # The rate keeps its last value when depth maps stop arriving, so
            # the newest frame's depth map must also be at most three frames
            # old.
            assert status["depth_age_ms"] <= ${toString (3 * 1000 * demoSlowdown / 30)}, status

        def pause(seconds):
            machine.sleep(seconds * ${toString demoSlowdown})
            if depth_expected:
                assert_depth_keeps_up()

        def switch_effect(effect_id, parameters=None, settle=2):
            global depth_expected
            params = " ".join(
                f"--param {shlex.quote(key)}={shlex.quote(value)}"
                for key, value in (parameters or {}).items()
            )
            if effect_id == "passthrough":
                as_alice("dp2 set-effect passthrough")
            else:
                as_alice(f"dp2 set-effect custom {shlex.quote(effect_id)} {params}")
            dp2_await("status", f'status["active_effect"]["id"] == "{effect_id}"')
            wait_new_frames(settle)
            depth_expected = effect_id != "passthrough"
            if depth_expected:
                assert_depth_keeps_up()
            pause(3)

        machine.wait_for_unit("display-manager.service")
        machine.wait_for_file("/run/user/1000/wayland-0")
        machine.wait_for_unit("default.target", "alice")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")

        # The capture takes longer than the idle delay, after which GNOME
        # locks the screen and disables extensions.
        as_alice("gsettings set org.gnome.desktop.session idle-delay 0")
        as_alice("gsettings set org.gnome.desktop.screensaver lock-enabled false")

        leave_startup_overview()

        as_alice("gsettings set org.gnome.shell disable-user-extensions false")
        as_alice("gnome-extensions enable dp2@orangesquash.org.uk")
        shell_await("extension", "dp2@orangesquash.org.uk")

        # The slowdown factor of St applies to every animation of the Shell.
        # The clock would run fast in the finished video, so a label with the
        # time at the start replaces it.
        shell_eval(
            "const St = imports.gi.St; "
            "St.Settings.get().slow_down_factor = ${toString demoSlowdown}; "
            "const clock = Main.panel.statusArea.dateMenu._clockDisplay; "
            "const fixed = new St.Label({text: clock.text, y_align: imports.gi.Clutter.ActorAlign.CENTER}); "
            "clock.get_parent().insert_child_above(fixed, clock); "
            "clock.hide(); 'ok'"
        )

        # Importing a looping video starts dp2 through socket activation.
        as_alice("dp2 import-video '${demoVideo}'")
        dp2_await("status", 'status["state"] == "streaming"')
        open_menu()
        wait_new_frames(2)

        # Launch native Adwaita PipeWire virtual camera viewer window on the left of the desktop.
        as_alice(
            "systemd-run --user --unit=dp2-demo-viewer --collect "
            "--setenv=WAYLAND_DISPLAY=wayland-0 "
            "--setenv=GSK_RENDERER=cairo "
            "dp2-demo-viewer"
        )
        shell_await("object", "Depth Pro 2 Virtual Camera", "--application", "", "--has", "showing")
        shell_eval("let w = global.get_window_actors().map(a => a.meta_window).find(w => w.get_title() === 'Depth Pro 2 Virtual Camera'); if (w) w.move_frame(false, 36, 290); 'ok'")
        open_menu()
        wait_new_frames(2)

        # GNOME Shell records its own screen. The finished video plays
        # ${toString demoSlowdown} times faster, so a low rate here is enough.
        assert_depth_keeps_up()
        as_alice(
            "systemd-run --user --unit=dp2-demo-recorder --collect "
            "--setenv=WAYLAND_DISPLAY=wayland-0 "
            "dp2-demo-recorder /tmp/dp2-screencast /tmp/dp2-recorder-ready "
            "${toString (builtins.ceil (2.0 * demoFramerate / demoSlowdown))}"
        )
        machine.wait_for_file("/tmp/dp2-recorder-ready")
        recorded_path = machine.succeed("cat /tmp/dp2-recorder-ready").strip()

        # 1. Depth Map (Turbo) and grouped menus
        machine.screenshot("gnome-effect-depth-map")
        pause(2)

        open_menu()
        pause(2)
        machine.screenshot("gnome-effects-menu")
        shell_eval(f"{QS}.menu.close(false); 'ok'")

        as_alice(
            "gdbus call --session --dest uk.org.orangesquash.dp2.Settings "
            "--object-path /uk/org/orangesquash/dp2/Settings "
            "--method org.gtk.Actions.Activate show-page \"[<'models'>]\" {}"
        )
        shell_await("object", "Allow Model Downloads", "--application", "dp2-settings", "--has", "showing")
        # A pause in the recording.
        pause(2)
        machine.screenshot("gnome-models-menu")
        as_alice(
            "gdbus call --session --dest uk.org.orangesquash.dp2.Settings "
            "--object-path /uk/org/orangesquash/dp2/Settings "
            "--method org.gtk.Actions.Activate show-page \"[<'effects'>]\" {}"
        )
        shell_await("object", "Options", "--application", "dp2-settings", "--has", "showing")
        # A pause in the recording.
        pause(2)
        machine.screenshot("gnome-settings-effects")
        machine.succeed("pkill -u alice -f dp2-settings || true")
        open_menu()
        pause(1)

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
        pause(2)

        # Stop screencast cleanly and export the recorded video into $out.
        # systemctl stop returns once the unit has stopped.
        as_alice("systemctl --user stop dp2-demo-recorder")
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

        # An animated AVIF is a video stream in an image file, which GitHub
        # shows in a README. An animated WebP of the same frames is four times
        # the size, because WebP encodes every frame as a still image.
        ffmpeg -y -loglevel error -i "$raw_video" \
          -vf "setpts=PTS/${toString demoSlowdown},fps=${toString demoFramerate},format=yuv420p" \
          -c:v libsvtav1 \
          -preset 6 \
          -crf 36 \
          -g 300 \
          -f avif \
          "$out/gnome-demo.avif"
      '';
    vmDmaBufCaptureTest = pkgs.testers.runNixOSTest {
      name = "dp2-dma-buf-capture";
      globalTimeout = 600;

      nodes.machine = {pkgs, ...}: {
        imports = [self.nixosModules.default];

        virtualisation = {
          memorySize = 4096;
          cores = 4;
        };

        hardware.graphics.enable = true;

        users.users.alice = {
          isNormalUser = true;
          uid = 1000;
          linger = true;
          # The kvm group owns /dev/udmabuf.
          extraGroups = ["audio" "video" "kvm"];
        };

        services.pipewire = {
          enable = true;
          wireplumber.enable = true;
        };

        systemd.user.services.dp2-test-camera = {
          description = "PipeWire camera with udmabuf DMA-BUF buffers";
          wantedBy = ["default.target"];
          after = ["pipewire.service"];
          wants = ["pipewire.service"];
          serviceConfig.ExecStart = lib.getExe config.packages.dp2-test-camera;
        };

        systemd.user.services.dp2-test-camera-mjpeg = {
          description = "PipeWire camera that sends Motion JPEG";
          wantedBy = ["default.target"];
          after = ["pipewire.service"];
          wants = ["pipewire.service"];
          serviceConfig.ExecStart = "${lib.getExe config.packages.dp2-test-camera} --node-name dp2-test-camera-mjpeg --format mjpeg";
        };

        services.dp2 = {
          enable = true;
          package = config.packages.dp2;
          inherit modelDir;
          extraArgs = ["--no-auto-download" "--gpu" "any"];
        };
        # The last subtests shorten the delays with a drop-in, which a
        # command-line option would override.
        systemd.user.services.dp2.environment = {
          DP2_STANDBY_AFTER = "never";
          DP2_RELEASE_MODEL_AFTER = "never";
        };

        environment.systemPackages = [
          dp2Await
          dp2Consume
          pkgs.jq
          pkgs.pipewire
        ];
      };

      testScript = ''
        import base64
        import json
        import shlex

        def as_alice(cmd):
            env = "export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
            return machine.succeed("su - alice -c " + shlex.quote(f"{env}; {cmd}"))

        def dp2_await(*args):
            command = "export XDG_RUNTIME_DIR=/run/user/1000; dp2-await " + shlex.join(args)
            return json.loads(machine.succeed("su - alice -c " + shlex.quote(command)))

        def inference_scopes():
            listed = as_alice("systemctl --user list-units --type=scope --state=active -o json 'dp2-infer-*'")
            return [unit["unit"] for unit in json.loads(listed)]

        machine.wait_for_unit("multi-user.target")
        machine.wait_for_unit("user@1000.service")
        machine.wait_for_file("/run/user/1000/pipewire-0")
        machine.wait_for_file("/run/user/1000/uk.org.orangesquash.dp2")

        with subtest("lavapipe imports the camera's DMA-BUFs"):
            dp2_await("sources", 'any(s["name"] == "dp2-test-camera" for s in sources)')
            as_alice("dp2 set-effect passthrough")
            as_alice("dp2 set-source dp2-test-camera")
            preview = dp2_await("preview", "--stage", "input", "--max-width", "160")
            assert (preview["width"], preview["height"]) == (160, 90), preview

            # The middle pixel of each of the camera's eight colour bars.
            rgba = base64.b64decode(preview["rgba_base64"])
            row = 45 * 160 * 4
            bars = [tuple(rgba[row + x * 4:row + x * 4 + 3]) for x in range(10, 160, 20)]
            assert bars == [
                (255, 255, 255),
                (255, 255, 0),
                (0, 255, 255),
                (0, 255, 0),
                (255, 0, 255),
                (255, 0, 0),
                (0, 0, 255),
                (0, 0, 0),
            ], bars

            journal = as_alice("journalctl --user -u dp2.service -o cat")
            assert "imported a camera DMA-BUF" in journal, journal
            assert "importing camera frames on the CPU" not in journal, journal

        with subtest("the virtual camera publishes the selected camera's frame size"):
            as_alice("dp2-consume /tmp/camera-mode.rgba target-object=dp2-depth")
            size = int(machine.succeed("stat -c %s /tmp/camera-mode.rgba"))
            assert size == 3 * 320 * 180 * 4, size

        with subtest("preview streams send the same frames as the byte previews"):
            for stage in ("input", "output"):
                streamed = dp2_await("preview-stream", "--stage", stage, "--max-width", "640")
                node = f"dp2-preview-stream-{stage}"
                assert streamed == {
                    "name": node,
                    "class": "Stream/Output/Video",
                    "size": streamed["preview_size"],
                    "preview_size": streamed["preview_size"],
                    "frames": 3,
                    "frames_equal_to_preview": 3,
                }, streamed
                as_alice(f"dp2-await node {node} --absent")

        with subtest("a camera that sends only Motion JPEG is decoded"):
            dp2_await("sources", 'any(s["name"] == "dp2-test-camera-mjpeg" for s in sources)')
            as_alice("dp2 set-source dp2-test-camera-mjpeg")
            dp2_await("status", 'status["input_format"] == "mjpeg"')
            start = dp2_await("status")["frames_processed"]
            dp2_await("status", f'status["frames_processed"] >= {start + 10}')
            preview = dp2_await("preview", "--stage", "input", "--max-width", "160")
            assert (preview["width"], preview["height"]) == (160, 90), preview

            # JPEG compression changes the bars' colours slightly.
            rgba = base64.b64decode(preview["rgba_base64"])
            row = 45 * 160 * 4
            bars = [tuple(rgba[row + x * 4:row + x * 4 + 3]) for x in range(10, 160, 20)]
            expected = [
                (255, 255, 255),
                (255, 255, 0),
                (0, 255, 255),
                (0, 255, 0),
                (255, 0, 255),
                (255, 0, 0),
                (0, 0, 255),
                (0, 0, 0),
            ]
            assert all(
                abs(a - b) <= 12 for bar, colour in zip(bars, expected) for a, b in zip(bar, colour)
            ), bars

        with subtest("frames slow down and recover while the camera's privacy shutter is closed"):
            as_alice("dp2 set-source dp2-test-camera")
            dp2_await(
                "status",
                'status["source_name"] == "dp2-test-camera" and (status["current_fps"] or 0) > 25',
            )

            # The camera stops for a second, then sends a placeholder at 9.6 fps.
            as_alice("systemctl --user kill --signal=USR1 dp2-test-camera.service")
            slowed = dp2_await("status", '(status["current_fps"] or 99) < 13')
            assert (
                slowed["state"],
                slowed["source_error"],
                slowed["input_format"],
                slowed["input_fps"],
            ) == ("streaming", None, "bgra", 30.0), slowed

            as_alice("systemctl --user kill --signal=USR1 dp2-test-camera.service")
            recovered = dp2_await("status", '(status["current_fps"] or 0) > 25')
            assert (recovered["state"], recovered["source_error"]) == ("streaming", None), recovered

        with subtest("a camera that disappears opens again when it comes back"):
            as_alice("systemctl --user stop dp2-test-camera.service")
            dp2_await("status", 'status["state"] == "waiting_for_source"')
            as_alice("systemctl --user start dp2-test-camera.service")
            back = dp2_await(
                "status",
                'status["state"] == "streaming" and status["source_error"] is None',
            )
            assert back["source_name"] == "dp2-test-camera", back

        with subtest("a camera that was left on starts on standby, loads no model and wakes for a reader"):
            machine.succeed("mkdir -p /run/systemd/user/dp2.service.d")
            machine.succeed(
                "printf '[Service]\\nEnvironment=DP2_STANDBY_AFTER=1 DP2_RELEASE_MODEL_AFTER=5\\n'"
                " > /run/systemd/user/dp2.service.d/standby.conf"
            )
            as_alice("systemctl --user daemon-reload")
            as_alice("systemctl --user restart dp2.service")

            # `pw-dump` lists the camera and enumerates its formats, as an
            # application does before it reads a camera. Neither wakes it.
            as_alice("dp2-await node dp2-depth")
            started = dp2_await("status")
            assert (
                started["state"],
                started["frames_processed"],
                started["source_name"],
                started["active_model"] is not None,
                started["accelerator"],
                inference_scopes(),
            ) == ("standby", 0, "dp2-test-camera", True, None, []), started

            as_alice("dp2-consume /dev/null target-object=dp2-depth")
            dp2_await("status", 'status["state"] == "standby" and status["frames_processed"] > 0')

        with subtest("the model loads when a frame needs depth, and its process stops while no frames are published"):
            as_alice("dp2 set-effect depth-map")
            assert inference_scopes() == []

            # The preview's watcher wakes the camera. The depth map is one
            # colour until the model has loaded.
            has_depth = "len(set(pixels(frame))) > 16"
            dp2_await("preview", "--stage", "output", "--max-width", "160", has_depth)
            scope, = inference_scopes()
            child = int(scope.removeprefix("dp2-infer-").removesuffix(".scope"))

            machine.succeed(f"dp2-await exit {child}")
            assert inference_scopes() == []
            dp2_await("preview", "--stage", "output", "--max-width", "160", has_depth)

        with subtest("a camera that was switched off stays off when the daemon starts"):
            as_alice("dp2 stop")
            as_alice("systemctl --user stop dp2.service")
            # The request starts the daemon through its socket.
            assert dp2_await("status")["state"] == "stopped"
      '';
    };
  in {
    checks = lib.optionalAttrs isLinux {
      vm-dma-buf-capture = vmDmaBufCaptureTest;
      vm-pipeline = vmPipelineTest;
      vm-camera-seat = vmCameraSeatTest;
      vm-gnome-extension = vmGnomeExtensionTest;
      vm-gnome-models = vmGnomeModelsTest;
    };

    packages = lib.optionalAttrs isLinux {
      demo-capture = demoCapture;
    };
  };
}
