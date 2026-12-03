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
  (`VideoSource`, `VideoSink`, `FrameImporter`, `DepthEstimator`,
  `AsyncDepthEstimator`, `FrameEffect`, `SourceFactory`, `ModelControl`,
  `EstimatorSink`, `Clock`, `StateObserver`), the CPU importer of captured
  buffers, built-in effects, model job types, preview downsampling, and the
  runtime pipeline engine. It has no OS, PipeWire, ONNX, or IPC dependencies.
- `crates/dp2-depth`: [Depth Pro 2][depth-pro-2] ONNX Runtime estimator via
  `ort` dynamic loading, supporting single-frame and temporally consistent
  streaming graphs (`past_*` / `present_*`) and optional focal-length
  estimation. It also contains the model cache, which downloads from Hugging
  Face with `reqwest` and verifies each file's SHA-256, and `ModelManager`,
  which runs model downloads and loads as background jobs. When a plugin offers
  several GPU devices, dp2 chooses the device with the same PCI address as the
  Vulkan device. Preprocessing and inference then use the same GPU. Microsoft's
  builds of ONNX Runtime 1.29 and later send telemetry by default, and they
  start it when the library initialises, before any API call can turn it off.
  dp2 turns off what the API controls, and a package must start dp2 with
  `ORT_DISABLE_TELEMETRY=1`, which ONNX Runtime reads at initialisation. The Nix
  package's wrapper sets it.
- `crates/dp2-inference`: the inference process. `dp2 infer` serves the
  `uk.org.orangesquash.dp2.Inference` Varlink interface on a socket that the
  daemon passes to it, with `Load`, `Bind`, `Infer`, `EstimateFocalLength`,
  `Reset` and `Unload`. `RemoteSession` starts the child, loads a model in it,
  and runs it through `dp2-depth`'s `TensorSession`. The tensors travel through
  sealed memfds, and the `inference-child` check compares the child's depth with
  the depth that the same model gives in-process. A child on MIGraphX reads the
  input tensor and writes the depth on the GPU, in DMA-BUFs that the daemon
  exports and the child imports after `BindTensor` and `BindOutput`
  ([inference-tensors.md](inference-tensors.md)). The child rewrites a model for
  a grid of patches of the frames' shape when it loads it, and the session
  starts a new child when frames of another shape arrive
  ([model-grid.md](model-grid.md)). The daemon loads models through
  `SupervisedSession`. When the child exits, its connection fails, or it misses
  its deadline, the frame gets an error and the session starts a new child on a
  later frame. MIGraphX gets 20 minutes for the first inference, which can
  include compilation. Other providers get 300 s. The deadline for the second
  inference is 300 s. After that, the deadline is eight times the typical
  inference time and at least 2 s. The wait before a new child starts is 0.5 s
  at first, doubles with each failure in a row up to 30 s, and resets after a
  frame succeeds. Under the `auto` provider preference, a child that crashes or
  hangs while it loads a model is started once more with the CPU provider. After
  three failures in a row under `auto`, later children use the CPU provider, and
  the status reports it. The daemon records both kinds of failure in
  `$XDG_STATE_HOME/dp2/provider-outcomes.json`, keyed by the model file, the
  ONNX Runtime and plugin libraries, and the Vulkan driver's version. Later
  loads of that model under `auto` skip a recorded provider, or start on the CPU
  after a recorded failure while loading, until one of those versions changes.
  When the daemon runs as a systemd user service, it puts each child in a
  transient scope unit, `dp2-infer-<pid>.scope`, in the daemon's slice and with
  `OOMPolicy=continue`, so an out-of-memory kill stops only the child. Outside
  systemd, as with `dp2 run` in a terminal, the child stays in the daemon's
  cgroup.
- `crates/dp2-gpu`: the Vulkan compute passes of the GPU frame path, written
  with `ash`, as [gpu-frame-path.md](gpu-frame-path.md) describes. The passes
  import captured frames, write the depth model's input tensor, resize each
  depth map to the frame, and run the effects. A depth map that the inference
  process wrote into a `DepthBuffer` is read where it is and never reaches host
  memory. The shaders are WGSL, and `build.rs` compiles them to SPIR-V with
  `naga`. The tests compare each pass with the CPU code for the same step and
  run on lavapipe in the `gpu-passes` check.
- `crates/dp2-vaapi`: a Motion JPEG decoder on VA-API, through `cros-libva`. It
  decodes on a thread of its own into linear surfaces, and the GPU importer
  reads the surfaces as DMA-BUFs. It builds on Linux only.
- `crates/dp2-graph`: ONNX graph inspection and rewriting in Rust, built on
  `prost` and a vendored `onnx.proto`. It extracts subgraphs, exposes
  intermediate tensors as outputs, converts a model to half precision while
  keeping chosen operators or nodes in single precision, and rewrites a Depth
  Pro 2 model for another grid of patches (`Model::to_patch_grid`). The
  `dp2-graph` binary runs these operations from the command line.
- `crates/dp2-pipewire`: Linux PipeWire capture source, virtual camera sink
  (`Video/Source`, `node.virtual=true`, `node.driver=true`), PipeWire source
  discovery, and looping video file import. GStreamer plays an imported file,
  with a hardware decoder where it has one, and each frame is published when it
  is due at the file's own frame rate. Non-Linux hosts compile the shared types
  and format helpers and return `PipeWireError::UnsupportedPlatform` at runtime.
- `crates/dp2-varlink`: Varlink control service (`uk.org.orangesquash.dp2`)
  using `zlink` with systemd `LISTEN_FDS` socket activation, plus a typed client
  proxy.
- `crates/dp2`: command-line daemon and Varlink control client.
- `crates/dp2-settings`: the Depth Camera settings application, built with
  gtk4-rs and libadwaita. Its state and the rules for what its pages show are
  plain Rust with unit tests on every platform. The GTK interface builds on
  Linux, follows the daemon's streams on a thread of its own, and makes every
  request through an application action, which `GApplication` exports on D-Bus.
- `crates/dp2-shell-preview`: the preview that the GNOME Shell extension shows.
  It consumes the daemon's PipeWire preview streams on the Shell's GLib main
  context and exposes a Cogl texture through a GObject and a typelib. It builds
  on Linux only.
- `crates/dp2-wire-ts`: generates the GNOME Shell extension's wire types and
  decoders from the service's interface description, so the extension decodes
  each reply as the daemon describes it. `just ts-generate` writes the module,
  which is not committed.
- `crates/dp2-test-hub`: a stand-in for the Hugging Face Hub that serves local
  model files with the same redirect and version headers, at a limited rate,
  optionally corrupted or offline. It lets tests download models without the
  network.
- `crates/dp2-test-camera`: a PipeWire camera whose buffers are DMA-BUFs that
  `/dev/udmabuf` makes from memfds. The DMA-BUF capture VM test uses it, because
  lavapipe maps each DMA-BUF that it imports for writing and PipeWire exports
  V4L2 camera buffers read-only.
- `extensions/dp2@orangesquash.org.uk`: TypeScript GNOME Shell 48–51 extension,
  compiled to ESM JavaScript, that adds a Depth Camera toggle to Quick Settings
  and an indicator to the top bar. It talks Varlink to the daemon over its Unix
  socket. Pure modules decide what the toggle, the indicator and the menu show,
  and vitest covers them.

[depth-pro-2]: https://github.com/apple-aiml-research/ml-depth-pro-2

## Varlink control interface

The daemon listens on `$XDG_RUNTIME_DIR/uk.org.orangesquash.dp2` (or adopts an
inherited systemd socket-activation descriptor when started by `dp2.socket`).
Standard `varlinkctl` works directly against the socket:

```sh
varlinkctl introspect "${XDG_RUNTIME_DIR}/uk.org.orangesquash.dp2" uk.org.orangesquash.dp2
varlinkctl call "${XDG_RUNTIME_DIR}/uk.org.orangesquash.dp2" uk.org.orangesquash.dp2.GetStatus '{}'
```

### Camera state and effects

`GetStatus` and `WatchStatus` report what the camera is doing now. Like
systemd's `ActiveState`, `state` includes the transitional states, and a change
that is still pending is a model job:

| `state`              | Meaning                                                                                                |
| -------------------- | ------------------------------------------------------------------------------------------------------ |
| `stopped`            | `Stop` released the input source and closed the virtual camera.                                        |
| `standby`            | The camera is on and nothing reads it. The input source is released and the virtual camera stays open. |
| `waiting_for_source` | No source delivers frames: none is selected, it is opening, or it ended.                               |
| `waiting_for_model`  | The active effect needs a model and none is loaded. Frames are published without a known depth.        |
| `streaming`          | Processed frames are being published.                                                                  |

`SetEffect` changes `active_effect` between two frames. An effect that needs
depth fails with `ModelRequired` until a model is installed, so the camera waits
for a model only at start-up, while the daemon installs its first model in the
background.

An effect that needs depth runs from the first frame. Until a model is loaded
and the estimator has finished its first depth map, the pipeline gives the
effect `DepthMap::unknown()`, a map in which no depth is known. The built-in
effects treat a pixel without a known depth as background, so a background blur
blurs the whole picture and a background replacement shows only its backdrop.
The camera therefore delivers frames while a model loads, and it never shows
what the effect is meant to hide.

The daemon runs the depth estimator on a thread of its own (`ThreadedDepth`).
The pipeline offers every frame to that thread. While the estimator works on a
frame, the thread keeps only the newest frame offered, and the estimator starts
that frame as soon as it finishes, so the rate of depth maps depends on the
inference time and not on when the camera's frames arrive. The pipeline applies
the newest finished depth map to every frame, so the camera keeps its own frame
rate and a depth map can be a few frames older than the frame that it is applied
to. If a depth result or the effect fails, the pipeline drops that frame and
continues with the next frame. It reports the reason as `frame_error` until a
frame is published with everything that its effect asks for: the frames without
a known depth that follow a failed depth result leave the error in the status.
`frames_dropped` counts the frames that were read and not published.

If the source fails, for example because its camera is unplugged, the pipeline
treats it as ended: `state` becomes `waiting_for_source`, and `source_error`
reports the reason until a source delivers a frame again. dp2 notices that a
camera has gone when PipeWire removes the camera's node, because PipeWire and
WirePlumber leave a stream whose camera has gone unlinked and paused without
reporting an error. When the lost source appears in the source list again while
the camera is on, the daemon opens it again.

While the camera is on and nothing reads its video, the daemon puts it on
standby. A reader is an application whose stream from the `dp2-depth` node is
running, or a client that watches the output preview. The camera's PipeWire
stream is `streaming` while a consumer's link to it runs and `paused` otherwise,
and the sink records that in a `CameraDemand`. When neither kind of reader has
existed for ten seconds while frames were published, the daemon releases the
input source, so the webcam's light goes out and no depth is estimated. The
`dp2-depth` node stays open, so applications still list the camera. When a
reader appears, the daemon opens the selected source again, and the reader
receives the first new frame: the sink forgets its last frame when the camera
goes on standby, so a frame from before the standby is never sent. `Stop`
switches a camera on standby off.

The daemon loads a model only when a frame needs depth. At start-up it selects
the remembered model, or the model that the command line gives, without loading
it: the model is the active model, and the status reports no `accelerator` for
it, because the execution provider is known only once a session exists. Effects
that need depth can be selected in that state. When a frame of such an effect
arrives and no model is loaded, the pipeline asks the model manager for the
selected model, and the manager runs the same job that `SetModel` runs. Until
the job has installed the model, `state` is `waiting_for_model` and the frames
are published without a known depth. A daemon that starts with its camera off or
on standby therefore starts no inference process. `SetModel` loads its model at
once, and a model that has to be downloaded first is downloaded and loaded as
before. If the load fails, the daemon withdraws the selection, so no model is
active until the user selects one.

Once the camera has published no frames for five minutes, because it is on
standby, switched off or without a source, the daemon also stops the inference
process, which frees the model's memory ([the inference process][release]). The
model stays the active model. The next frame that needs depth starts a new
process, and the frames until its first depth map are published without a known
depth.

Both delays are settings. The status reports them as `standby_after_seconds` and
`release_model_after_seconds`, where null means never. `SetStandbyAfter` and
`SetReleaseModelAfter` change them while the daemon runs, as
`dp2 set-standby-after` and `dp2 set-release-model-after` do, and a new delay
applies at once. The daemon saves them with the other choices. `--standby-after`
and `--release-model-after`, or `DP2_STANDBY_AFTER` and
`DP2_RELEASE_MODEL_AFTER`, decide the delays that the daemon starts with, before
the saved ones.

[release]: inference-process.md#restarts

The daemon saves whether the camera is switched on, and a camera on standby is
switched on. A daemon that starts idle puts a camera that was on straight on
standby: it opens the `dp2-depth` node before any frame exists and leaves the
source closed, so applications list the camera and the webcam stays off until
one of them reads it. Nothing but socket activation starts the daemon. The GNOME
extension sends one request to the socket when it starts and finds the unit
stopped, so in a GNOME session the daemon runs from login.

The daemon creates the `dp2-depth` virtual camera when it publishes its first
frame. Requesting the effect or the source that is already selected leaves the
pipeline unchanged.

The daemon saves the active effect, the active model and the camera in use in
`$XDG_CONFIG_HOME/dp2/settings.toml` whenever one of them changes, and starts
with them again. `--model`, `--source`, and `--effect` with the other effect
options, take precedence over the saved choices. The daemon ignores a saved
effect that it can no longer build and a saved model that is no longer in the
catalogue, and it opens the default camera when the saved camera has gone. An
imported video is not saved, because it exists only while the daemon runs. A
daemon that starts with `--idle` opens no source: it starts with the camera off
and the saved camera selected, so `Start` opens that camera.

`SetMotionCompensation` turns motion-compensated depth on or off for the frames
after the call, as [motion-compensated-depth.md](motion-compensated-depth.md)
describes, and the status reports the setting as `motion_compensation`. The
daemon saves it with the choices above, and `--motion-compensation` takes
precedence over the saved setting. `dp2 set-motion-compensation on|off` makes
the same call.

`WatchStatus`, called with `more`, sends the status and sends it again after
every change. A change to `state`, the effect, the model, the source or
`frame_error` is sent at once. While frames are processed, the metrics
(`frames_processed`, `frames_dropped`, `current_fps` and the timings) are sent
at most once a second. The status also reports `input_fps`, the source's nominal
frame rate, `input_format`, the format in which the source sends its frames,
`depth_fps`, the rate at which depth maps finish, and `accelerator`, the
execution provider that runs the active model with the kind of device that it
uses. A camera can send fewer frames than its nominal rate, for example while
its privacy shutter is closed, so `current_fps` shows the rate at which frames
actually arrive.

The preview images are not part of the status. `GetPreview` returns the newest
frame of a stage: `input`, the frames that the source delivers, or `output`, the
frames that the virtual camera publishes. `WatchPreview`, called with `more`,
sends the newest frame and then each new frame. A client that reads slowly
receives fewer frames, because changes that arrive while a reply is being sent
are combined into the next reply.

`ListSources` lists the cameras and the imported videos. `WatchSources`, called
with `more`, sends the list and sends it again whenever a camera or an imported
video appears or disappears. The daemon keeps the list from PipeWire's registry
events, so a camera that is plugged in or unplugged reaches clients at once. An
imported video disappears from the list when its stream ends.

### Stopping and starting

`Stop` releases the input source, closes the virtual camera and clears the
previews, and the daemon keeps running with its effect, model and selected
source. `Start` opens the selected source again, and the virtual camera
reappears with the next frame. If that source cannot be opened, `Start` fails
and the camera stays stopped. A source chosen while the camera is stopped is
opened by `Start`. Both methods change nothing when the camera is already in the
requested state. `Shutdown` exits the daemon.

While a client follows `WatchPreview` for the input stage, its stream keeps the
input open. `Stop` then closes only the virtual camera, and the input preview
keeps changing. A stream of the input stage that starts while the camera is
stopped opens the selected source, and the input closes when the last such
stream ends while the camera is stopped. If a stream has kept the input open,
`Start` keeps reading it and brings back only the virtual camera.

### Model jobs

Selecting a model and refreshing the cache can take minutes, so the daemon runs
them as jobs. `SetModel` and `RefreshModels` queue a job and return it at once.
The job has a numeric `id`, a `state` (`waiting`, `running` or `finished`) and,
once finished, a `result` (`done`, `failed` or `canceled`). Called with `more`
and `notify_job_changes`, the methods keep sending the job's state and download
progress until it finishes:

```sh
varlinkctl call --more "${XDG_RUNTIME_DIR}/uk.org.orangesquash.dp2" \
  uk.org.orangesquash.dp2.SetModel '{"id": "b", "notify_job_changes": true}'
```

`SetModel` states which model should be active, so repeating it changes nothing.
If a job is already switching to that model, the daemon returns that job. If the
model is already active, the daemon cancels any job that is switching to another
model and returns a job that is already finished. `RefreshModels` likewise
returns the unfinished refresh job if there is one. The previous model keeps
producing depth until the new one has loaded. Refreshing the active model loads
the new version and switches to it in the same way.

The daemon also reports a restart of the inference process as a job, of kind
`restart_model`, which `ListModels` and `WatchModels` include. The job starts
running when the process fails and finishes as `done` when a new process has
loaded the model. If another model replaces the restarting one first, the job
finishes as `canceled`. The process restarts itself, so a client cannot start
such a job. `CancelJob` on one has no effect, and the job keeps running until
the restart ends.

When a model loads on CUDA, MIGraphX or WebGPU, the daemon queues a
`make_variant` job, as [model-variants.md](model-variants.md) describes. If the
model cache has a half-precision variant that passed its check on that provider,
the job loads it. Otherwise the job calibrates the model on the latest input
frame in `dp2 infer` children, converts it, checks the variant against the model
on the CPU, and loads the variant if it passes. Depth runs on the original model
until then. A variant that fails its check fails the job, and the original model
stays in use. While the input has no frame to calibrate on, for example because
the camera is off, the job ends without making a variant, and the daemon queues
it again when the input delivers its first frame. Refreshing the active model to
a new version queues the job for the new file.

Each built-in model is pinned to one commit of its repository, with the SHA-256
and size of its file at that commit. Selecting a model that is not downloaded
fetches the pinned revision and checks the bytes against the pinned SHA-256, so
a change to the repository does not reach a machine by itself. `RefreshModels`
is the request to move on: it asks the repository for its newest revision,
downloads it if it differs, and records it in the cache's manifest as the locked
revision of that model. Later downloads of the model take the locked revision,
also after `RemoveModel` has deleted the file. A refresh trusts the repository
at that moment, because it verifies the download against the SHA-256 that the
repository reports.

`ListModels` lists every known model, including the ones that are not
downloaded, and reports whether the daemon may download models in `downloads`:

- `allowed`: the daemon downloads a model when it is selected or refreshed.
- `off`: the user turned downloads off. A `remote` model cannot be selected,
  `RefreshModels` fails, and `SetDownloadsAllowed` can turn downloads on again.
- `locked`: the daemon was started with `--no-auto-download` or has no model
  cache. Downloads behave as for `off`, and `SetDownloadsAllowed` with `true`
  returns `DownloadsLocked`.

`SetDownloadsAllowed` saves the choice in `$XDG_CONFIG_HOME/dp2/settings.toml`
before applying it, so it applies again when the daemon next starts. If the file
cannot be written, the call returns `SettingsNotSaved` and the policy does not
change. Turning downloads off cancels the running refresh and any switch to a
model that is not downloaded. `dp2 set-downloads on|off` makes the same call.

`WatchModels`, called with `more`, sends the models, the unfinished jobs and
`downloads`, and sends them again after every change, including each percent of
download progress.

The GNOME extension follows the `ActiveState` of the `dp2.service` user unit
through systemd's D-Bus interface. While the unit is active, the extension
follows `WatchStatus`, `WatchSources` and `WatchModels`, and lists the effects
once. While the unit is inactive, the extension opens no connection, because
connecting to the socket would start the daemon. A user action, such as turning
the camera on, starts the daemon through socket activation. While its menu is
open and the daemon runs, the extension follows `WatchPreview` for the output.
It follows model downloads through `WatchModels`, and when a download fails it
reads the reason from the model's last job. A failure is notified only while the
Quick Settings menu is closed; otherwise the menu shows it.

`RemoveModel` deletes a model's downloaded file, or its partial download, from
the cache. `ListModels` reports a model as `removable` when all of these hold:

- the model has a file or a partial download in the download cache;
- the model is not active;
- the model has no unfinished job;
- no refresh is running.

Models from `--model`, `--model-dir` or `--extra-model` are never removable.
Removal works under `--no-auto-download` too.

An interrupted or cancelled download keeps its partial file,
`.tmp-<model>@<commit>.part` in the cache directory, and the next download of
the same revision continues it. A partial file is removed when its bytes are
wrong, when a newer revision is downloaded, when the model is removed, or when
nothing has resumed it for seven days. A lock on the partial file stops two
daemons that share a cache directory from writing it at the same time.

`ListJobs` lists unfinished jobs, `GetJob` returns one (and follows it when
called with `more` and `notify_job_changes`), and `CancelJob` cancels one. In
`ListModels`, each model has a `state` of `local` or `remote` and the `job_id`
of an unfinished job that selects it. A job keeps running if the client that
started it disconnects, and any client can follow it with `GetJob`.

Like systemd, the daemon keeps no history of finished jobs: `GetJob` returns
`NoSuchJob` once a job has finished. The outcome stays on the models instead, as
the `Result` of a systemd unit does. Each model's `last_job` gives the id, kind
and result of the most recent job for that model, what a refresh did with it,
and a message for a failure, a cancellation or a refresh warning. It stays until
the next job for the model ends. A client that started a job and was not
following it when it ended, for example because the screen was locked, finds the
outcome by the job's id.

## Development commands

Enter the Nix development shell (`nix develop`) and use `just`:

```sh
just check       # clippy, unit tests, doctests, cargo doc, cargo-deny, cargo-audit, REUSE, TypeScript checks and tests, nix flake check
just ts-check    # tsc --noEmit and oxlint for the GNOME Shell extension and its tests
just ts-test     # vitest unit tests for the GNOME Shell extension
just vm-test     # run Linux NixOS VM integration tests (vm-pipeline, vm-gnome-extension and vm-gnome-models)
just record-demo # capture the GNOME screencast and the effect screenshots again into docs/demos/
nix fmt          # format Rust, Nix, TypeScript, CSS, JSON, Markdown, and shell scripts
```

### Demo capture

`just record-demo` builds the `demo-capture` package, which is a NixOS VM test,
so it runs in the Nix sandbox on any `x86_64-linux` builder with KVM and needs
no graphics card. The VM's CPU estimates depth a few times a second, which is
far below the video's 30 frames per second, so the capture runs slowed down by
the factor `demoSlowdown` in `nix/vm-tests.nix`:

- the demo video's timestamps are stretched by the factor, so the daemon
  receives its frames that much more slowly and has a depth map ready for each;
- GNOME Shell's animations and the pauses of the test script take that many
  times as long;
- a label with the time at the start replaces the top bar's clock;
- the final step plays the recording faster by the same factor and writes it as
  an animated AVIF at `demoFramerate` frames per second.

The daemon, the effects and the interfaces are the ones that the packages
install, and every frame of the result was computed by them. After every
recorded pause the test checks what the interfaces check before they show their
warning, that depth finishes at least 60% of the frames, and that the newest
frame's depth map is at most three frames old. A builder that is too slow for
the factor, or a model that stops, therefore gives an error and no recording. A
capture takes about 25 minutes.

### Benchmark

The `benchmark` example measures depth inference with one execution provider and
one model on the frames of a video. It prints a JSON report with the time to
load the model, the frame times, the time of each stage, and how far the depth
is from the depth that the CPU provider gives.

```sh
cargo run --release -p dp2 --example benchmark -- \
    --video testdata/flower.webm --model depthpro2-s-stream4.onnx \
    --provider migraphx --provider-library migraphx-ep=libdp2-migraphx.so
```

Timings belong to one machine, so the repository has no recorded numbers. To
catch a regression, save a report on the machine and pass it to later runs with
`--baseline report.json`. The program then exits with an error if the median
frame takes more than 15% longer than the baseline's, if the mean relative
difference from the reference depth grew by more than 0.002, or if more depths
are not finite. `--allowed-slowdown` and `--allowed-difference` change the two
limits. A baseline that was recorded with another provider or model is refused.

The frames are scaled to `--width` by `--height`, which default to 1280x720, and
the models get a grid of patches of that shape unless `--exported-grid` keeps
the exported one. The report includes the size of the model's input.

`--child path/to/dp2` runs the measured model in a `dp2 infer` child, as the
daemon does. Only then does MIGraphX read the input tensor and write the depth
on the GPU. `--host-depth` returns the depth through host memory, to measure
what the depth buffer saves, and the report says which share of the depth maps
stayed on the GPU.

## Running the daemon manually

```sh
dp2 run \
  --source my-camera \
  --sink-name dp2-depth \
  --model-dir "${HOME}/.local/share/dp2/models"
```

Without `--source`, the daemon opens the default camera if one is available.
Otherwise, the daemon waits for a client to select a camera or import a video
over Varlink. Use `--idle` to start without opening any camera.

### Execution provider plugins

ONNX Runtime 1.23 and later also load execution providers from plugin libraries,
such as the WebGPU provider, which runs on any GPU with a Vulkan driver. Use
`--provider-library` or the colon-separated list in `DP2_PROVIDER_LIBRARIES` to
register plugin libraries. `dp2` also registers known plugins in the same
directory as the ONNX Runtime library. A GPU device from a plugin comes before
the built-in providers. When you choose a provider with `--execution-provider`,
`dp2` uses a plugin's device for that provider if one is registered, such as
AMD's MIGraphX plugin, `libmigraphx-ep.so`. When registering a renamed MIGraphX
library from the command line, pass
`--provider-library migraphx-ep=/path/to/library.so`.

### Consumers on WirePlumber 0.5.14

On WirePlumber 0.5.14, a capture stream must specify `media.type=Video` to link
to the virtual camera. The requirement applies whether the consumer selects the
camera by `node.name` or by `object.serial`. For example, this pipeline reads
three frames from the default dp2 output:

```sh
gst-launch-1.0 pipewiresrc target-object=dp2-depth num-buffers=3 \
  stream-properties="props,media.type=Video,media.category=Capture,media.role=Camera" \
  ! fakesink
```
