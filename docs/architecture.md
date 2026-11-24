<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Architecture and development

This document covers the internal workspace layout, control protocol, test
suites, and build tooling for contributors working on `dp2`.

## Workspace layout

The Rust workspace separates domain logic from operating system, machine
learning, and IPC adapters through dependency-injection traits:

- `crates/dp2-core`: video frame and depth map domain types, traits
  (`VideoSource`, `VideoSink`, `DepthEstimator`, `FrameEffect`, `EffectFactory`,
  `SourceFactory`, `ModelFactory`, `Clock`, `StateObserver`), built-in effects,
  preview downsampling, and the runtime pipeline engine. It has no OS, PipeWire,
  ONNX, or IPC dependencies.
- `crates/dp2-depth`: [Depth Pro 2][depth-pro-2] ONNX Runtime estimator via
  `ort` dynamic loading, supporting single-frame and temporally consistent
  streaming graphs (`past_*` / `present_*`), optional focal-length estimation,
  and `ModelCatalog` for runtime model switching.
- `crates/dp2-pipewire`: Linux PipeWire capture source, virtual camera sink
  (`Video/Source`, `node.virtual=true`, `node.driver=true`), PipeWire source
  discovery, and looping video file import via FFmpeg. Non-Linux hosts compile
  the shared types and format helpers and return
  `PipeWireError::UnsupportedPlatform` at runtime.
- `crates/dp2-varlink`: Varlink control service (`uk.org.orangesquash.dp2`)
  using `zlink` with systemd `LISTEN_FDS` socket activation, plus a typed client
  proxy.
- `crates/dp2`: command-line daemon and Varlink control client.
- `extensions/dp2@orangesquash.org.uk`: TypeScript GNOME Shell 47–50 top-bar
  extension compiled to ESM JavaScript, communicating directly with the Varlink
  Unix socket and rendering an inline `St.ImageContent` preview.

[depth-pro-2]: https://github.com/apple-aiml-research/ml-depth-pro-2

## Varlink control interface

The daemon listens on `$XDG_RUNTIME_DIR/uk.org.orangesquash.dp2` (or adopts an
inherited systemd socket-activation descriptor when started by `dp2.socket`).
Standard `varlinkctl` works directly against the socket:

```sh
varlinkctl introspect "${XDG_RUNTIME_DIR}/uk.org.orangesquash.dp2" uk.org.orangesquash.dp2
varlinkctl call "${XDG_RUNTIME_DIR}/uk.org.orangesquash.dp2" uk.org.orangesquash.dp2.GetStatus '{}'
```

## Development commands

Enter the Nix development shell (`nix develop`) and use `just`:

```sh
just check       # clippy, unit tests, doctests, cargo doc, cargo-deny, cargo-audit, REUSE, TypeScript, nix flake check
just ts-check    # tsc --noEmit and oxlint for the GNOME Shell extension
just vm-test     # run Linux NixOS VM integration tests (vm-pipeline and vm-gnome-extension)
just record-demo # rebuild the 60 fps GNOME 50 screencast and all effect screenshots into docs/demos/
nix fmt          # format Rust, Nix, TypeScript, CSS, JSON, Markdown, and shell scripts
```

## Running the daemon manually

```sh
dp2 run \
  --source my-camera \
  --sink-name dp2-depth \
  --model-dir "${HOME}/.local/share/dp2/models"
```

Use `--idle` (or omit `--source`) to start without an active capture stream and
wait for a client to select a camera or import a video over Varlink.
