<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# GPU frame path

Status: accepted, and implemented in part. Capture, the Vulkan passes, the
effects and the output buffers work as this note and the notes that extend it
describe: [GPU output buffers][output-buffers], [GPU previews][previews] and
[inference tensors][tensors]. Three parts are not implemented:

- Explicit synchronisation through `SPA_META_SyncTimeline` and the hand-over of
  DMA-BUF `sync_file`s. The passes wait for their own Vulkan fences.
- Negotiation of the DRM device with `SPA_FORMAT_VIDEO_deviceId`.
- ONNX Runtime's interop API. No provider on the machines that dp2 has been
  tested on imports Linux handles through it, and the inference tensors note
  records what dp2 does in its place.

[output-buffers]: gpu-output-buffers.md
[previews]: gpu-previews.md
[tensors]: inference-tensors.md

## Context

`dp2` copies every frame on the CPU. Capture copies the mapped PipeWire buffer
into a `Vec`, converting YUV to RGB on the way. Preprocessing resizes the frame
into an `ndarray`, which ONNX Runtime then uploads to the GPU, and ONNX Runtime
downloads the depth map again afterwards. The effects run on the CPU. The sink
clones each frame to send it to its PipeWire thread, then copies it into the
output buffer. At 1080p an RGBA frame is about 8 MB, so each avoidable copy
moves about 240 MB/s at 30 frames per second.

The aim is for `dp2` to add as little as possible to the video path on a wide
range of Linux machines: NVIDIA, AMD and Intel GPUs, machines without a GPU, and
many cameras and consumers. A frame stays on the GPU unless something requires a
copy. Every hand-over uses the mechanism that the component documents: format
and buffer negotiation, buffer ownership, and explicit synchronisation. `dp2`
does not work around a component's interface.

## Decision

### One PipeWire thread

`dp2` runs one PipeWire main loop on a dedicated thread, with one context, one
core connection and one registry listener. The thread creates every stream.
Other threads send it commands through `pipewire::channel` and receive frames
and events over channels. A `pw_thread_loop` is not needed, because no other
thread calls PipeWire directly.

pipewire-rs's `Buffer` queues the buffer back when it is dropped, so it cannot
describe a buffer that the GPU is still reading or writing. `dp2` wraps
`dequeue_raw_buffer` and `queue_raw_buffer` in its own buffer type, which
returns the buffer only when the GPU work on it has finished. Filling buffers
that `dp2` allocates, and the synchronisation metadata, need `libspa-sys`.

### Capture

For each raw format, `dp2` offers PipeWire two `EnumFormat` objects, following
PipeWire's [DMA-BUF negotiation][pw-dmabuf]:

- one with `SPA_FORMAT_VIDEO_modifier` listing the modifiers that the GPU can
  import, which always includes `DRM_FORMAT_MOD_LINEAR`;
- one without a modifier, which every camera path can match.

It offers MJPEG only when no raw mode provides the requested size and frame
rate. `MAP_BUFFERS` is not used.

`dp2` imports each plane of a DMA-BUF as a separate single-plane Vulkan image,
using the plane's offset and pitch, and converts YUV to RGB in a compute shader.
NV12 becomes `R8` and `R8G8` images, I420 becomes three `R8` images, and YUY2
becomes an `R8G8B8A8` image at half width. Importing planes separately works on
RADV, anv, NVIDIA and lavapipe. RADV has no YUY2 format, and lavapipe rejects
multi-planar images with modifiers. A Y′CbCr sampler is an optional optimisation
where the driver advertises it for the modifier. Each import acquires ownership
from `VK_QUEUE_FAMILY_FOREIGN_EXT` and releases it again after use.

If a buffer cannot be imported, or the machine has no GPU, `dp2` maps the
buffer, brackets its reads with `DMA_BUF_IOCTL_SYNC`, and uploads or processes
it on the CPU.

MJPEG is decoded with VA-API where the GPU offers `VAProfileJPEGBaseline`.
Vulkan Video has no JPEG decoder. `dp2-vaapi` reads each frame's headers (frame,
quantisation and Huffman tables, restart interval and scan) and passes them to
libva through `cros-libva`, whose JPEG buffer types are on its main branch. The
decoded surface is exported once with `vaExportSurfaceHandle` as `DRM_PRIME_2`,
and the GPU importer reads it like a camera's DMA-BUF, with the JPEG's
full-range YCbCr. A thread of the decoder's own keeps libva's objects, which
cannot move between threads, and opens the device when the first frame arrives.

The decoder chooses the surface from the JPEG's chroma subsampling: YUY2 for
4:2:2, which cameras send, and NV12 for 4:2:0. AMD's JPEG engine writes the
image's own subsampling and does not convert it, so a 4:2:2 image decoded into
an NV12 surface overruns the chroma plane. On bonington this reset the GPU. The
decoder also checks that the export is one linear memory object with the planes
that the importer reads. radeonsi's surfaces are linear, so the importer needs
no tiled-image import.

Frames with other subsampling, and every frame after the decoder fails, are
decoded on the CPU with `zune-jpeg`, and the GPU importer uploads the RGBA
result. On bonington (radeonsi, Mesa 26.1.8), VA-API takes 0.2 to 0.5 ms of the
process's CPU time per frame at 720p and 1080p, against 5.5 ms or more for the
CPU decoder. A frame takes 3.7 ms at 720p and 8.2 ms at 1080p from start to
finish, most of it waiting for the decoder.

[pw-dmabuf]:
  https://gitlab.freedesktop.org/pipewire/pipewire/-/blob/1.6.6/doc/dox/internals/dma-buf.dox

### Frames inside `dp2`

A camera usually has about four buffers, and depth estimation takes far longer
than one frame interval, so a frame that keeps a camera buffer for the whole
pipeline step stalls capture. Each captured buffer is therefore converted into a
frame that `dp2` owns as soon as it arrives, while PipeWire still owns the
buffer. The capture stream gives the buffer to a `FrameImporter`, a port in
`dp2-core`, on the PipeWire thread, and queues the buffer back when the import
returns.

- The CPU importer decodes the buffer into RGB or RGBA in host memory, as
  capture does today.
- The GPU importer uploads a mapped buffer, or imports a DMA-BUF, and converts
  it into RGBA in a buffer on the GPU. The import returns once that conversion
  has finished.

A `VideoFrame` keeps its pixels in host memory or on a device. A device frame is
a `DeviceFrame` trait object, which `dp2-gpu` implements and downcasts. The
depth estimator's preprocessing and the GPU effects read a device frame where it
is, and the GPU effects return device frames. Code that needs bytes, such as a
CPU effect, the previews or the memory sink, asks the frame for them. The first
request downloads a device frame, and the frame keeps that copy for later
requests. On an integrated GPU the device buffers are host-visible cached
memory, so a download is one copy in system memory.

The GPU effects write into output buffers from a pool, so a frame that the
preview keeps is never overwritten by the next frame.

### Vulkan

The frame path uses `ash` directly. wgpu 30 imports single-plane DMA-BUFs and
accepts extra semaphores, but only through `unsafe` hal access. It has no API to
export memory or semaphores, and it cannot record queue-family ownership
transfers or allocate images from a modifier list. With `ash`, one component
owns image layouts, ownership transfers and semaphores. Shaders are compiled to
SPIR-V at build time.

The device enables `VK_KHR_external_memory_fd`,
`VK_EXT_external_memory_dma_buf`, `VK_EXT_image_drm_format_modifier`,
`VK_EXT_external_memory_host`, `VK_KHR_external_semaphore_fd`,
`VK_EXT_queue_family_foreign` and timeline semaphores. `dp2` checks every format
and modifier combination with `vkGetPhysicalDeviceImageFormatProperties2` before
offering it, and offers only the combinations that pass.

### Inference

A compute shader resizes and normalises the frame into the model's input tensor
in a linear buffer. CUDA and HIP cannot import DMA-BUFs with modifiers, so this
pass is needed in any case. It replaces the CPU preprocessing.

ONNX Runtime 1.24 added an [external-resource interop API][ort-interop], which
imports Vulkan memory and timeline semaphores as `OPAQUE_FD` handles. Where the
selected execution provider implements it, `dp2` passes the tensor and the depth
map through it, so both stay on the GPU. On Linux, only the TensorRT RTX
provider implements it today. Every other provider receives the tensor in
mapped, host-visible memory as an ordinary CPU tensor. On integrated GPUs that
memory is system memory, so the cost is small. On discrete GPUs it means about
10 to 20 MB per frame over PCIe in each direction. More machines get the GPU
path as ONNX Runtime's providers implement the API, without vendor-specific code
in `dp2`.

The `ort` crate does not wrap the interop API. dp2 makes no upstream
contributions, so it would call the API through `ort::sys`, as the inference
tensors note describes.

ONNX Runtime 1.23 and later load execution providers from plugin libraries
through `RegisterExecutionProviderLibrary`, and sessions use the devices that
the plugins report. The WebGPU provider ships this way as
`libonnxruntime_providers_webgpu.so` (the `onnxruntime-ep-webgpu` package, which
needs ONNX Runtime 1.24.4 or later) and runs on Vulkan through Dawn on Linux.
ONNX Runtime defines no search path for plugins, so `dp2` registers the
libraries in its configuration (`--provider-library`, `DP2_PROVIDER_LIBRARIES`)
and the plugins that it knows in the ONNX Runtime library's directory. A package
only has to install a plugin there or list it in the configuration, so the
mechanism does not depend on Nix. ONNX Runtime 1.23 also removed the ROCm
provider, so `dp2` stops trying it.

[ort-interop]: https://onnxruntime.ai/docs/api/c/struct_ort_interop_api.html

### Effects

Each effect has a compute-shader implementation, which `dp2` uses on a machine
with a GPU, and a CPU implementation for machines without one. Both
implementations are maintained and optimised with the same care. The tests check
each shader against its CPU implementation.

### Output

The virtual camera stream connects with `DRIVER | ALLOC_BUFFERS`, so `dp2`
allocates its buffers. It offers, in order:

1. the modifiers that the GPU can export for BGRA and RGBA, with
   `MANDATORY | DONT_FIXATE`, fixated in two steps after a test allocation;
2. a memory variant, preferring NV12, which halves the bytes per frame compared
   with RGBA.

For the memory variant, `dp2` allocates memfd buffers and imports them into
Vulkan with `VK_EXT_external_memory_host`, so the effect shader writes the
output straight into the memory that the consumer reads. If the driver cannot
import that memory, `dp2` reads the frame back into it.

Current consumers take the memory variant:

- Chromium and Firefox use PipeWire cameras only behind settings that are off by
  default, and then map a single plane.
- OBS's camera source accepts only memory buffers.
- GNOME Snapshot requests system memory.

The memory variant is therefore the path that most frames take, and it has to be
as fast as the DMA-BUF variant.

On machines with more than one GPU, `dp2` negotiates the DRM device with
`SPA_FORMAT_VIDEO_deviceId` once it can rely on PipeWire 1.6.

### Synchronisation

Every hand-over goes through a `sync_file`:

- Where both peers support PipeWire's explicit sync (`SPA_META_SyncTimeline`,
  PipeWire 1.2 and later), `dp2` converts the acquire point to a `sync_file` and
  signals the release point from one. The RELEASE feature from PipeWire 1.6 lets
  a consumer return a buffer without signalling.
- Otherwise `dp2` uses the DMA-BUF's implicit fences, through
  `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` and `DMA_BUF_IOCTL_IMPORT_SYNC_FILE` (Linux
  6.0 and later).

In Vulkan, `dp2` imports each `sync_file` as a temporary `SYNC_FD` wait on a
binary semaphore, and exports one from the semaphore that its submission
signals. It does not import DRM syncobjs as `OPAQUE_FD`, because the Vulkan
specification gives that handle type only limited use outside Vulkan.

Camera buffers go back to PipeWire only after the GPU has finished reading them.
A camera usually has about four buffers, so keeping one longer than necessary
stalls capture.

## Consequences

- The frame path needs a new crate built on `ash`. Where pipewire-rs and `ort`
  do not wrap an interface that it needs, dp2 calls the interface through their
  `-sys` crates.
- Without the interop API, inference costs one round trip through host memory
  per frame. That is the remaining copy on AMD and Intel GPUs today.
- Consumers that accept only memory buffers cost one write from the GPU into
  shared memory per frame.
- Effects have two implementations to keep in step, and the tests compare them.

## Testing

- Unit tests cover negotiation and the synchronisation state machine through
  fakes. They run on macOS too.
- The whole path runs in a NixOS VM test, on lavapipe with `udmabuf` and the
  Vulkan validation layers. A camera producer (the `vivid` driver or a small
  producer in the test) feeds `dp2`, and two consumers read the output: one
  takes DMA-BUF and one takes only memory. The output is compared with the CPU
  effects. lavapipe exports `-1` as its `sync_file`, so this test does not
  exercise real fence timing or explicit sync.
- Real hardware covers fence timing, explicit sync, VA-API and cameras. A
  machine with an AMD Radeon 860M (RADV, Mesa 26.1) and three cameras is
  available for this. NVIDIA and Intel need further test machines.

## Unverified

- Whether every GPU driver imports the vmalloc-backed DMA-BUFs that `uvcvideo`
  exports. NVIDIA may refuse them.
- Whether `VK_EXT_external_memory_host` accepts mapped memfd memory on every
  driver.
- How PipeWire treats a second consumer with different capabilities after the
  first has fixed the output buffers.
- How TensorRT RTX is packaged on Linux.
