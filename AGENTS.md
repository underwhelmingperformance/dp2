<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Agent rules

## Project

`dp2` reads video frames from an existing PipeWire video device on Linux. It
runs Depth Pro 2 depth estimation and applies an effect to each frame. The
processed feed appears as a new virtual camera in PipeWire. The daemon uses
Varlink to control the active effect and pipeline state at runtime. The initial
effect is a depth-map visualiser.

Use British English for project-owned prose.

## Architecture

- `dp2-core` contains the domain model, the dependency-injection traits
  (`VideoSource`, `VideoSink`, `OutputDevice`, `SourceFactory`, `FrameImporter`,
  `HardwareJpegDecoder`, `DepthEstimator`, `EstimatorSink`, `ModelControl`,
  `FrameEffect`, `Clock`), the `CpuImporter` of captured buffers, the
  `EffectRegistry` of built-in effects, the `JobBoard` of model jobs, the motion
  estimate that moves a depth map to a later frame (`LumaPyramid`,
  `MotionField`), and the pipeline engine with its `PipelineController`. It has
  no OS, PipeWire, ONNX, or IPC dependencies, and all unit tests run without
  side effects.
- `dp2-depth` implements `DepthEstimator` with Depth Pro 2 ONNX models via `ort`
  dynamic loading. Preprocessing and postprocessing are pure functions with unit
  tests that require no model files. The crate also contains the model
  catalogue, the download cache (`ModelCache`, with resumable, checksummed
  downloads from the Hugging Face Hub), and `ModelManager`, which implements
  `ModelControl` by running model jobs one at a time.
- `dp2-gpu` contains the Vulkan compute passes of the GPU frame path
  (`docs/gpu-frame-path.md`), written with `ash`, including the pass that moves
  each depth map with the scene (`docs/motion-compensated-depth.md`). Its
  shaders are WGSL, which `build.rs` compiles to SPIR-V with `naga`. Most of the
  workspace's `unsafe` code is here. The tests compare each pass with the CPU
  code that it replaces; they need a Vulkan device, and the `gpu-passes` check
  runs them on lavapipe.
- `dp2-inference` runs the depth model in a child process, as
  `docs/inference-process.md` describes. The child is `dp2 infer`, which serves
  the `uk.org.orangesquash.dp2.Inference` Varlink interface on a socket that the
  daemon passes as `LISTEN_FDS`. `RemoteSession` implements `dp2-depth`'s
  `TensorSession` over that interface, and the tensors travel through sealed
  memfds. A child on `MIGraphX` instead reads the input tensor from a DMA-BUF of
  the daemon's GPU and writes the depth into another (a `DepthBuffer` of
  `dp2-gpu`), which it imports through the HIP runtime that the plugin has
  loaded. `RemoteSession` kills a child that misses its `Deadline`, and
  `SupervisedSession` starts a new child when the child or its connection fails,
  after a delay that `Backoff` doubles with each failure in a row. The child
  rewrites a model for a grid of patches of the frames' shape when it loads it,
  and `SupervisedSession` also starts a new child when frames of another shape
  arrive (`docs/model-grid.md`). When the daemon runs as a systemd user service,
  each child runs in a transient scope unit, which the daemon creates with
  `zbus`. It builds on Linux only.
- `dp2-graph` reads and rewrites ONNX graphs in Rust, with `prost` and a
  vendored `onnx.proto`, so preparing a model for a runtime needs no Python
  tooling. It inspects models, extracts subgraphs, exposes intermediate tensors
  as outputs, converts models to half precision with chosen operators or nodes
  kept in single precision, and rewrites a Depth Pro 2 model for another grid of
  patches, so one exported model serves any aspect ratio. Its `dp2-graph` binary
  offers the same operations.
- `dp2-vaapi` implements `HardwareJpegDecoder` with VA-API through `cros-libva`,
  which is a git dependency because its JPEG buffer types are not yet released.
  It reads baseline JPEG headers in safe Rust and decodes on a thread of its own
  into linear surfaces, which the GPU importer reads as DMA-BUFs. The header
  parser and the checks of the surface layout have unit tests on every platform;
  the decoder builds on Linux only.
- `dp2-pipewire` implements `VideoSource` and `VideoSink` on Linux via
  `pipewire`. Non-Linux platforms compile the shared types and format helpers
  and return `PipeWireError::UnsupportedPlatform` at runtime.
- `dp2-varlink` exposes the `uk.org.orangesquash.dp2` Varlink interface via
  `zlink` over a Unix domain socket, plus a typed client proxy.
- `dp2` is the CLI binary that parses arguments with `clap`, configures
  `tracing` observability, and wires the adapters together. Its daemon puts the
  camera on standby while nothing reads it, stops the inference process while no
  frames are published, and starts a camera that was left on in standby
  (`docs/architecture.md`).
- `dp2-settings` is the Depth Camera settings application, built with gtk4-rs
  and libadwaita. Its state, commands and page rules are plain Rust with unit
  tests on every platform; the GTK interface in `src/linux` builds on Linux
  only. Every user request is an application action, which `GApplication`
  exports on D-Bus. `just po-update` regenerates the translation template.
- `extensions/dp2@orangesquash.org.uk` is the GNOME Shell extension, written in
  TypeScript: a Quick Settings toggle with a top-bar indicator. It talks Varlink
  to the daemon directly over the socket. Pure modules (`state.ts`, `views.ts`,
  `performance.ts`, `jobLedger.ts`) decide what it shows and return typed
  descriptions, and `text.ts` translates them. Its unit tests run with vitest
  against stubs for the `gi://` modules and the Shell's `extension.js`
  (`just ts-test`), and `just ts-check` runs `tsc` and `oxlint`.
- `dp2-shell-preview` consumes PipeWire previews on the Shell's GLib main
  context. It exposes a Cogl texture through a GObject and a typelib. It imports
  DMA-BUFs through EGL and uploads shared-memory frames into a reused texture.
  It builds on Linux only.
- `dp2-wire-ts` generates the extension's wire types and decoders
  (`src/generated/wire.ts`, not committed) from the service's interface
  description. `just ts-generate` writes them, and `ts-check` and `ts-test` run
  it first. Brands for identifier fields come from a table in the generator.
- `dp2-test-hub` mimics the Hugging Face Hub by serving local model files over
  HTTP. The `dp2-depth` tests use the crate directly. The VM tests for GNOME run
  its binary.
- `dp2-test-camera` is a PipeWire camera for the DMA-BUF capture VM test. It
  allocates its buffers as memfds, turns them into DMA-BUFs with `/dev/udmabuf`,
  and shows colour bars, as raw BGRA or, with `--format mjpeg`, as JPEG images.
  lavapipe imports a DMA-BUF by mapping it for writing, so it cannot import the
  read-only DMA-BUFs that PipeWire exports from V4L2 cameras.

## Licensing and provenance

- Every file starts with `SPDX-FileCopyrightText` and `SPDX-License-Identifier`
  headers following REUSE 3.0, or is listed in `REUSE.toml`.
- Generated files (`Cargo.lock`, `flake.lock`, `nix/wrapscallion/sources.json`)
  are listed in `REUSE.toml` with `SPDX-FileCopyrightText = "NONE"` and
  `CC0-1.0`.

## Rust style

- `lib.rs`, `mod.rs`, and re-export files contain only module declarations and
  re-exports.
- Clippy is strict via `[workspace.lints]`. Fix what a lint reports, or use
  `#[expect(lint, reason = "...")]` when a lint genuinely does not apply.
- `missing_docs` applies across the workspace. Every public item has a doc
  comment and every public function or method has a doctest.
- Declare every dependency once in `[workspace.dependencies]` and reference it
  with `workspace = true` in member crates.
- Use `thiserror` with `#[from]` for error types.

## Unsafe code

- `unsafe_code` is denied across the workspace. `unsafe` code is for what no
  maintained crate offers through a safe API: Vulkan through `ash`, PipeWire's
  raw buffers, ONNX Runtime and HIP interfaces that `ort` does not wrap, and
  kernel interfaces such as `mmap` and ioctls, and the Shell preview's Cogl and
  GLib C APIs. When a crate covers the use safely, as `memmap2` and `zerocopy`
  do, use the crate.
- Agree new `unsafe` code with the maintainer before adding it.
- Each module or function that contains `unsafe` code says why with
  `#[expect(unsafe_code, reason = "...")]`. Each `unsafe` block has a
  `// SAFETY:` comment that states what it relies on, and each `unsafe fn`
  documents its contract under `# Safety`. To find every site, search for
  `expect(unsafe_code`.
- Keep `unsafe` code behind small safe types that establish its invariants, and
  test each path against a safe reference, as the GPU passes are tested against
  the CPU code.

## Testing

- Unit tests use deterministic fakes and spies with zero side effects.
- Use `pretty_assertions::assert_eq!`, `rstest`, and `assert_matches!`, and
  assert on whole values.
- Never call `unwrap()` in tests; use `?` or `expect()` with a useful message.
- Integration tests run inside the Linux VM against an isolated PipeWire daemon,
  a video-backed PipeWire source device, a real Depth Pro 2 ONNX model, and the
  live Varlink control socket.
