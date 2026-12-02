<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Inference in a separate process

Status: accepted. Two parts were implemented differently from the description
below:

- The tensors. Both processes read and write each slot with `pread` and
  `pwrite`, and neither maps a slot or imports it into Vulkan. On MIGraphX the
  child reads the input tensor from a DMA-BUF and writes the depth into another,
  both of which the daemon's GPU exports. `Infer` therefore has no timeline
  values. [The inference tensors note][tensors] records the decision.
- Depth at its own rate. The pipeline offers every frame, and the estimator's
  thread keeps the newest one and starts it when the estimator finishes.
- The resize of the depth map. The estimator returns the map at the model's
  size. A GPU effect resizes it to the frame in its own submission, and a CPU
  effect resizes it once for each map.

[tensors]: inference-tensors.md

## Context

The daemon loads ONNX Runtime and its execution providers into the process that
captures from the camera and publishes the virtual camera. Each provider brings
a vendor runtime: OpenVINO today, and the WebGPU plugin with Dawn, ROCm with
MIGraphX, or CUDA with TensorRT on the machines where they apply. These
libraries are large, and they are written and tested against their own
toolchains:

- Opening Vulkan before loading ONNX Runtime already broke the daemon once. RADV
  brought an older `libstdc++` into the process than ONNX Runtime needs, so
  `dp2` now loads ONNX Runtime first (`load_onnx_runtime`).
- A crash in vendor code ends capture and removes the virtual camera from every
  application that uses it.
- Most machines load at least one provider that they cannot use.

Firefox runs hardware-accelerated inference in a sandboxed utility process. The
parent downloads models and passes them to the utility process as file
descriptors, and it caps restarts ([HWInference][firefox]). systemd isolates its
own helpers the same way, as worker processes that it starts and supervises.

The depth model's tensors are small next to the frames: 3.7 MB for the 640×480
fp32 input and 1.2 MB for the depth map. Inference takes tens to hundreds of
milliseconds, so a hand-over between processes costs little, provided that it
does not copy the tensors.

[firefox]:
  https://firefox-source-docs.mozilla.org/toolkit/components/ml/HWInference.html

## Decision

### Processes

The daemon keeps capture, preprocessing, the effects, output, the Varlink
service and the model cache. Inference runs in a child process, which the daemon
starts by executing its own binary again with an `infer` subcommand through
`/proc/self/exe`. The child therefore always comes from the same build as the
daemon, even when a package is upgraded while the daemon runs. systemd starts
its executor the same way ([execute.c][sd-executor]).

The daemon stops linking ONNX Runtime. `dp2-depth`'s session code moves behind
the `infer` subcommand, and the model catalogue, the cache and the manager stay
in the daemon. The ONNX Runtime environment that the package sets up today
(`ORT_DYLIB_PATH`, the provider libraries, `--execution-provider`,
`--provider-library` and `--ort-threads`) goes to the child.

One child hosts every session for one backend. When the user switches models on
the same backend, the new session loads in the same child while the old one
keeps producing depth, so the runtime is not initialised twice. A switch to
another backend starts a second child, and the daemon stops the first once the
new model has loaded.

On platforms other than Linux, where memfds and pidfds do not exist, the
estimator stays in the daemon's process as it is today.

[sd-executor]:
  https://github.com/systemd/systemd/blob/0f5327a0baca8ad5cf0b366c64014813b7810fe0/src/core/execute.c#L552-L607

### Channel

The daemon and the child talk Varlink, like the daemon and its clients. The
daemon creates a connected `SOCK_STREAM` socket pair and passes one end to the
child as descriptor 3, with `LISTEN_FDS=1` and `LISTEN_FDNAMES=varlink`. The
child serves its interface on that connection. This is how systemd's
`sd_varlink_connect_exec()` starts a helper ([sd-varlink.c][sd-varlink-exec]),
and the [Varlink specification][uapi-varlink] allows a connected socket in place
of a listening one. File descriptors travel with the message that uses them;
`zlink` supports this in both directions, as systemd's `mountwork` does for its
replies. The daemon closes its copy of the child's end, so it sees the
connection close when the child exits.

The interface, `uk.org.orangesquash.dp2.Inference`, has these methods:

- `Load`: the model's file descriptor, a session identifier, the backend and its
  options, and optionally the focal-length model's descriptor. The child maps
  the file and loads it from memory without copying it. It replies with the
  session's inputs and outputs, their element types and shapes, the provider and
  device that it uses, and the device's Vulkan driver and device UUIDs.
- `Bind`: the slots (below) for a session, once the daemon has allocated them to
  fit the shapes that `Load` reported.
- `Infer`: a session, a slot, the focal length, and the timeline value at which
  the input is ready. The reply contains the inference time, the focal length
  when the graph estimates it, and the timeline value at which the depth map is
  ready.
- `Reset`: forget a session's temporal state, as `DepthEstimator::reset` does.
- `Unload`: close a session.

Errors are Varlink errors with typed parameters. The daemon maps them, and the
child's exit status or signal, to new `DepthError` variants. The interface name
includes its version, so a mismatch fails at the first call.

The per-frame messages are a few hundred bytes of JSON, which costs microseconds
next to inference. If that ever matters, Varlink's upgrade lets the connection
switch to a compact protocol after setup.

[sd-varlink-exec]:
  https://github.com/systemd/systemd/blob/0f5327a0baca8ad5cf0b366c64014813b7810fe0/src/libsystemd/sd-varlink/sd-varlink.c#L243-L350
[uapi-varlink]: https://uapi-group.org/specifications/specs/varlink/

### Depth at its own rate

Today `Pipeline::step` calls `DepthEstimator::estimate` and applies the effect
to the same frame, so the camera can run no faster than inference. With a child,
the estimator becomes asynchronous: the pipeline submits a frame when a slot is
free and keeps the newest completed depth map with the timestamp of its frame.
Each output frame uses the newest depth map, so the camera keeps its own frame
rate, and a slow, hung or restarting child only makes the depth older. A frame
and its depth map can therefore come from different moments. The pipeline
reports the age of the depth map in its status, and effects that need exact
alignment can choose to wait.

This changes the `DepthEstimator` port from one call into a submission and a
completion. The in-process estimator implements the same port.

### Tensors

Each slot has an input tensor and the outputs that `Load` reported. The daemon
allocates them once a session has loaded, and allocates new ones for each new
child, because a child that has died may still have GPU work writing into its
old slots. There are two ways to share a slot's memory:

- **Host memory.** The daemon allocates each tensor in a memfd created with
  `MFD_ALLOW_SEALING`, rounded up to `minImportedHostPointerAlignment`, and
  seals it against growing and shrinking, so a misbehaving child cannot make the
  daemon fault. It seals input tensors with `F_SEAL_FUTURE_WRITE` once its own
  writable mapping exists, so the child can map them only for reading. The
  daemon imports the input into Vulkan with `VK_EXT_external_memory_host`, so
  the preprocessing pass writes straight into it, and keeps its mapping for as
  long as the Vulkan memory exists, because Vulkan does not own imported host
  memory. The child gives ONNX Runtime the input as a tensor over its mapping
  and binds the outputs as output buffers, so the provider writes in place.
  Where a provider supports ONNX Runtime's `HOST_ALLOCATION` import, the child
  uses it so the provider can treat the memory as pinned.
- **Device memory.** Where the provider can import external memory through ONNX
  Runtime's [interop API][ort-interop], and the child's device has the same
  driver and device UUIDs as the daemon's, the daemon exports the slots' Vulkan
  buffers as `OPAQUE_FD`, and the tensors never leave the GPU. `dp2-gpu` records
  the UUIDs of the device that it opens, so the daemon can compare them with the
  ones that `Load` reported.

The daemon treats the outputs as untrusted: it checks the depth map for values
that are not finite or out of range before an effect uses it.

[ort-interop]: https://onnxruntime.ai/docs/api/c/struct_ort_interop_api.html

### Synchronisation

On the host path, the method calls order the work: a slot belongs to the child
from `Infer` until its reply.

On the device path, ONNX Runtime's interop API imports only timeline semaphores
(`ORT_EXTERNAL_SEMAPHORE_VK_TIMELINE_SEMAPHORE_OPAQUE_FD`), not `sync_file`s. At
`Bind`, the daemon exports one Vulkan timeline semaphore in each direction as
`OPAQUE_FD`, which the Vulkan specification allows to be passed with
`SCM_RIGHTS`. `Infer` and its reply then contain only 64-bit timeline values, so
no descriptors travel per frame. This is an exception to
[the GPU frame path](gpu-frame-path.md)'s rule against `OPAQUE_FD` semaphores:
the rule concerns PipeWire peers, and ONNX Runtime offers no other handle type.

### Supervision

The daemon starts each child with a pidfd (`pidfd_spawn`) and registers the
pidfd and the connection with its event loop, so it learns of an exit without
polling. It detects these failures:

- **Exit or crash.** The pidfd becomes readable, or the connection closes.
- **Hang.** Loading a model has a 300 s deadline. A MIGraphX session gets 20
  minutes for its first successful inference because the plugin can compile the
  model on that call. For other providers, the first inference has a 300 s
  deadline. The first inference time does not enter the running average. The
  second inference has a 300 s deadline and supplies the first timing sample.
  Later calls get eight times the running average, with a minimum of 2 s. The
  daemon kills a child that misses a deadline. A child that is blocked in a
  driver may take time to die, and its GPU memory stays allocated until it does,
  so the replacement may fail to allocate at first.
- **Out of memory.** Each child has a memory limit in its own transient scope.
  The kernel can kill the child when the scope runs out of memory. The scope's
  parent slice keeps the kernel's OOM kill count after systemd removes the
  scope. The daemon reports the OOM kill and restarts a running model with
  backoff. An OOM kill does not count as a provider failure.

### Transient scopes

Under systemd, the daemon asks the user's service manager to put each child in a
transient scope unit, such as `dp2-infer-1234.scope`, with `StartTransientUnit`
on D-Bus. The scope uses a dedicated child slice beneath the daemon's service
slice. The daemon passes the child's pidfd (`PIDFDs`), `OOMPolicy=continue`,
`MemoryMax=` and `CollectMode=inactive-or-failed`. Each inference child has an
11 GiB limit by default, including the children that run a variant's quality and
speed checks. Each model-variant worker that calibrates and converts models has
a 15 GiB limit.

| Child          | `dp2 run` option              | NixOS and Home Manager option         |
| -------------- | ----------------------------- | ------------------------------------- |
| Inference      | `--inference-memory-max`      | `services.dp2.inferenceMemoryMax`     |
| Variant worker | `--variant-worker-memory-max` | `services.dp2.variantWorkerMemoryMax` |

Both limits accept a positive byte count, a binary size such as `8G` or `8GiB`,
or `infinity`. The existing `--child-memory-max` and
`services.dp2.childMemoryMax` set both limits. A specific limit takes precedence
for its child.

For each kind of child, the default is twice its largest measured peak, rounded
up to a whole GiB, with a minimum of 4 GiB. The largest variant worker peak on
Bonington was 7,841,517,568 bytes (7.30 GiB), during CPU calibration of Base
FP32.

The following inference scope peaks are in bytes. The Bonington runs used the
packaged MIGraphX gfx1152 plugin with ONNX Runtime 1.31.0, separate empty
compiled-model caches and a looping test video. The runs overlapped. We reset
`memory.peak` after load and after the first depth result, then sampled 32 later
inference durations reported by the daemon.

| Model      |          Load | First inference | Steady inference |
| ---------- | ------------: | --------------: | ---------------: |
| Small FP32 |   578,691,072 |   3,071,627,264 |    2,736,525,312 |
| Small FP16 |   381,116,416 |   2,088,259,584 |    1,944,612,864 |
| Base FP32  | 2,150,846,464 |   5,659,389,952 |    4,800,835,584 |
| Base FP16  |   958,799,872 |   3,498,889,216 |    3,069,063,168 |

The first inference on Base FP32 took 444 s and peaked at 5.27 GiB, the largest
inference peak. Compilation runs in the same scope as inference, so the default
includes its peak.

systemd recommends scopes for a manager that starts its own processes
([CGROUP_DELEGATION][delegation]). A scope manages processes that something else
starts, and the process that started them remains their parent and collects
their exit status ([systemd.scope][scope]). The child therefore appears in
`systemctl --user status`, its log lines and core dumps are attributed to its
scope, and an administrator can set resource limits for it. GNOME starts
applications in transient `app-*.scope` units the same way. The daemon never
writes to the cgroup file system, and its own unit needs no delegation.

The child waits for its first `Load` call before doing any work, so the daemon
creates the scope before it sends that call. Outside systemd, as with `dp2 run`
in a terminal, there is no service manager to ask, and the child stays in the
daemon's cgroup.

[delegation]: https://systemd.io/CGROUP_DELEGATION/
[scope]:
  https://www.freedesktop.org/software/systemd/man/latest/systemd.scope.html

### Restarts

Restarts follow systemd-userdbd's supervision of its workers
([userdbd-manager.c][userdbd]). The daemon tells permanent failures from
transient ones. An exec failure, a missing provider library, an interface
version mismatch or a provider that cannot create a session falls back to the
next backend at once, ending with the CPU. A crash or a hang restarts the child
with an exponential backoff, like `RestartSteps=` and `RestartMaxDelaySec=`, and
repeated crashes fall back. The daemon records such outcomes, keyed by the
versions of ONNX Runtime, the provider and the driver, so a provider that
crashes on a model is not retried at every login. It limits the child's core
dumps, because a dump of several gigabytes delays both the restart and the
report.

The daemon also stops the child on purpose. Once the camera has published no
frames for five minutes, the daemon asks the estimator to release what it can
load again, and `SupervisedSession` drops its child, which frees the model's
memory. The next inference starts a child without a backoff, because nothing
failed. The model remains the active model while no child runs.

A restart is a model job, like any other change of model, so the daemon's status
and the clients see it. Starting a child after a release is reported as the same
job. The proxy estimator's `Drop` closes the connection and leaves reaping to
the event loop, so dropping it never blocks the pipeline thread.

Process isolation does not isolate the GPU. A GPU reset caused by the child's
work can also lose the daemon's Vulkan device, so `dp2-gpu` needs device-lost
handling before a crash in a provider can leave the camera running in every
case.

[userdbd]:
  https://github.com/systemd/systemd/blob/0f5327a0baca8ad5cf0b366c64014813b7810fe0/src/userdb/userdbd-manager.c#L36-L280

### What the child needs

The child needs the model descriptors, the slots, the GPU device nodes
(`/dev/dri`, and `/dev/kfd` for ROCm), `/sys` and `/proc` for device discovery,
the provider libraries, and a writable cache directory for compiled models. The
daemon passes the same compiled model directory to each replacement child.
MIGraphX can reuse models that the previous child finished compiling. The
default is `$XDG_CACHE_HOME/dp2/compiled` (or `~/.cache/dp2/compiled`). Use
`dp2 run --compiled-model-dir` to set it. The daemon keeps network access for
downloads; the child does not need it. Restricting the child with namespaces,
Landlock or seccomp can come later without changing the interface. Some systemd
sandboxing directives do not suit it: in a user unit they need unprivileged user
namespaces, which some distributions restrict, and `MemoryDenyWriteExecute=`
breaks providers that generate code, such as oneDNN, OpenVINO and CUDA.

### Probing

The daemon asks a child which backends work: the child registers the provider
libraries, lists the devices that ONNX Runtime reports, and replies. Only plugin
providers report devices; the built-in ones report only that they are compiled
in, and a provider can list a device and still fail to create a session. The
daemon therefore treats a probe as a hint, and the first `Load` as the test. It
keeps probe results with the failure records above.

## Out of scope

Two related changes need designs of their own:

- **Several devices.** Running the model on the CPU and a GPU at once, or
  splitting it between them, changes frame pacing, mixes results of different
  precision, and moves activations between children every frame.
- **Model variants.** Deriving half-precision or split graphs in the model cache
  affects removal, refreshes and checksums, and the conversion should run as a
  cancellable job.

## Consequences

- Vendor runtimes no longer share the daemon's address space. The `libstdc++`
  load order stops mattering, and a crash or hang in a provider no longer ends
  capture, unless it also resets the GPU.
- The camera keeps its frame rate whatever inference does, at the cost of depth
  that can lag the frame.
- `dp2-depth` splits into the model cache and manager, which the daemon keeps,
  and the session code, which moves to the child. Preprocessing and the resize
  of the depth map to the frame move into the daemon.
- Each child loads its own copy of ONNX Runtime and its provider, so a backend
  switch briefly runs two runtimes.
- The daemon gains a D-Bus client for systemd's manager, because
  `StartTransientUnit` is a D-Bus method. It uses Varlink for everything else.

## Testing

- An in-process implementation of the inference interface lets the unit tests
  cover slots, ordering, resets, deadlines, failures, fallbacks and restarts
  without starting a process.
- The integration tests start real children with the CPU provider. They kill
  one, and stop one with `SIGSTOP` to trigger the deadline, and check that the
  daemon recovers. They wait for the pidfd and for status updates, not for
  elapsed time; the deadline itself comes from the session's measured time.
- The VM tests run the daemon as today, so they exercise the child too. A VM
  test checks that the child runs in its own scope, and that an OOM kill of the
  child, forced through the scope's `MemoryMax=`, leaves the camera running.
- bonington covers the device-memory path and the GPU providers.

## Unverified

- Which providers implement ONNX Runtime's interop API for Vulkan memory on
  Linux. NVIDIA's TensorRT RTX provider is the only confirmed one.
- Whether every provider writes into a bound output in host memory.
- Whether every driver accepts a memfd mapping through
  `VK_EXT_external_memory_host`, which the GPU frame path also lists.
- The cost of a Varlink round trip per frame, which should be measured.
