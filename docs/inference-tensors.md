<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Inference tensors

Status: accepted. This note extends the tensors section of
[inference-process.md](inference-process.md). The decision is at the end.

## Context

The daemon preprocesses each frame on the GPU into a 1x3x480x640 `f32` tensor
(3.7 MB) in host-visible memory. `RemoteSession` sends it to the inference child
through a sealed memfd, and the child returns the 480x640 depth map (1.2 MB)
through a second memfd. Both sides use `pread` and `pwrite`, so neither maps the
memfds and the crate needs no `unsafe` code.

For the input tensor, the daemon copies the tensor into a `Vec<f32>`, converts
it to bytes and writes them. The child reads the bytes and converts them back to
floats. On bonington, timed with a scratch test over 200 frames:

| Step                 | Time per frame |
| -------------------- | -------------- |
| Collect the tensor   | 0.11 ms        |
| Convert and `pwrite` | 0.31 ms        |
| `pread` and convert  | 0.20 ms        |

The output takes about a third of that, so the copies cost about 0.8 ms per
frame. Inference itself takes 48 ms with the MIGraphX plugin and about 190 ms
with OpenVINO on the CPU, so the copies are 1.7 % and 0.4 % of a frame.

With a GPU provider, ONNX Runtime copies the input from host memory to the
device again before the model runs.

## Options

### Mapping the memfds in both processes

Both processes would map each memfd with `mmap`. The GPU preprocessing could
then write the tensor into the daemon's mapping, and the child would build an
ONNX Runtime tensor over its mapping with `CreateTensorWithDataAsOrtValue`,
which does not copy. This removes all four copies of the input and the copies of
the output.

It needs `unsafe` code in both processes. A mapping of shared memory is a slice
that another process can change at any time, so the code has to guarantee that
neither side touches a slot while the other writes it. The `Infer` call already
orders the accesses: the daemon writes before it sends `Infer`, and the child
writes the output before it replies. The `unsafe` code would rest on that
protocol, not on the type system, and a child that keeps writing after its reply
could change a depth map that the daemon is reading.

RADV cannot import a memfd into Vulkan (`VK_EXT_external_memory_host` rejects
shmem pages), so the GPU preprocessing could not write into the mapping
directly. It would write into Vulkan memory exported as a DMA-BUF, and the child
would map the DMA-BUF. That also needs `unsafe` code in dp2-gpu to export the
memory, which the output path already does.

The saving is at most 0.8 ms per frame.

### GPU memory through ONNX Runtime's interop API

ONNX Runtime 1.24 added `OrtInteropApi`, which imports external memory and
semaphores into an execution provider's device and creates tensors over the
imported memory. In 1.27.1 the only Linux handle types are a Vulkan opaque file
descriptor (`VK_MEMORY_OPAQUE_FD`) for memory and a Vulkan timeline semaphore as
an opaque file descriptor. The header has a to-do for DMA-BUFs, and there is no
`sync_file` type.

Of the providers below, only NVIDIA's implements those handle types:

| Provider                      | Imports on Linux                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| MIGraphX plugin 1.0.0 (AMD)   | No. Its importer accepts only D3D12 memory, on Windows, and it implements no semaphores. |
| WebGPU plugin 0.5.0 and 0.6.0 | No. Its factory has no importer.                                                         |
| CPU                           | No. It reads host memory through `CreateTensorWithDataAsOrtValue`.                       |
| NvTensorRtRtx (NVIDIA)        | Yes, opaque file descriptors for memory and semaphores.                                  |

The MIGraphX plugin uses any tensor whose memory info is a HIP device without a
copy. The child could therefore import the Vulkan memory with
`hipImportExternalMemory` itself and wrap the HIP pointer in a tensor. That
needs bindings to HIP, `unsafe` code in the child, and the ROCm runtime in the
child's closure, and nobody has checked whether HIP imports RADV's opaque file
descriptors on gfx1152. It would also make the MIGraphX backend depend on code
outside ONNX Runtime's API.

### Calling the interop API through `ort::sys`

`ort-sys` 2.0.0-rc.15 has `OrtApi::GetInteropApi` but declares `OrtInteropApi`
as an opaque struct. dp2 could declare a `#[repr(C)]` copy of the function table
(13 function pointers in 1.25 and later) and the descriptor structs, and call
them without changes to `ort`. The table has no version field. ONNX Runtime only
appends to it, so dp2 would have to check the runtime's version before reading
past the 11 entries of 1.24, and keep the copy matched to a tested ONNX Runtime
release. This is a few dozen lines of `unsafe` FFI in dp2-depth, next to the
existing function that reads the PCI address. It has no use until a provider on
dp2's machines imports Linux handles.

### Sealed memfds, one per frame

`memmap2`'s safe `map_if_safe` maps a memfd that has write and shrink seals, so
a child could read a sealed tensor without `unsafe` code. A seal cannot be
removed, so every frame would need a new memfd, and creating, filling, mapping
and unmapping 3.7 MB each frame costs about as much as the copy that it saves.

## Experiments on bonington

Two scratch programs ran on bonington (gfx1152, RADV, ROCm 10.1, MIGraphX plugin
1.0.0, ONNX Runtime 1.29) in a sandbox:

- `hipImportExternalMemory` imports memory that RADV exports, both as an opaque
  file descriptor and as the DMA-BUF that dp2-gpu already exports, and HIP reads
  the same bytes that Vulkan wrote. `hipHostRegister` accepts a memfd mapping
  but rejects a mapping of a DMA-BUF.
- The MIGraphX plugin runs Depth Pro 2 on a tensor that `ort`'s
  `TensorRefMut::from_raw` builds over the imported HIP pointer, with the memory
  information of the plugin's device. The depth map is identical to the depth
  map from a host tensor. HIP's log shows an allocation and a copy from host to
  device of the tensor on every run with a host tensor, and neither with the
  device tensor.

## Decision

1. The slots stay, and both processes write and read them from the float slices
   through byte views, without intermediate buffers. The input's round trip
   dropped from about 0.61 ms to 0.26 ms per frame.
2. When the child runs the MIGraphX plugin, the input tensor stays on the GPU:
   - The GPU preprocessing writes the tensor into memory that dp2-gpu exports as
     a DMA-BUF, and releases it to other APIs after each frame.
   - The daemon passes the DMA-BUF to the child once, and again whenever the
     preprocessing pass is rebuilt.
   - The child imports it with `hipImportExternalMemory`, from the HIP runtime
     that the plugin has already loaded, so the process has one copy of HIP.
   - Each `Infer` then builds the input tensor over the HIP pointer with
     `TensorRefMut::from_raw`. The daemon writes no slot, and the plugin copies
     nothing.
   - With any other provider, or when the import fails, the child declines the
     DMA-BUF and the daemon writes the slot as before. When inference on the
     imported memory fails, the daemon writes the slot and runs the frame again,
     and uses the slot from then on.

   Inference returns before the daemon preprocesses the next frame, so one
   buffer is enough. The depth map returned through its slot at first, and
   [Depth output](#depth-output) describes how it stays on the GPU too.

   This needs `unsafe` code in the child for the HIP calls and in dp2-depth for
   `from_raw`. It uses no fork: `ort`'s public API, HIP's public API and the
   plugin's handling of HIP tensors.

3. When AMD's plugin imports Linux handles through `OrtInteropApi`, the child
   moves to that API, which removes the HIP calls.

## Temporal state

A streaming graph such as `depthpro2-s-stream4.onnx` has eight state tensors of
1x6x4800x64 `f32`, 59 MB in total: the attention keys and values of the previous
four frames for each of its four cross-frame layers. The graph reads them as
`past_*` inputs and writes them, shifted by one frame, as `present_*` outputs.
The state is 16 times the size of the input tensor.

`DepthSession` first passed the state to `Session::run` as host tensors and took
the outputs back as host tensors. ONNX Runtime then copied 59 MB to the device
before every inference and 59 MB back after it.

`StreamState` now allocates two sets of state tensors with the session's
allocator for the device's memory. Each run reads one set as its `past_*` inputs
and receives the other as preallocated `present_*` outputs, and the two sets
swap after every frame. The first frame, and the first frame after a reset,
reads zeros from host memory. This uses `Session::run_with_options` and
`OutputSelector::preallocate` from `ort`, with no `unsafe` code. IO binding
would also keep the state on the device, but `ort`'s `IoBinding::bind_input`
clones a tensor that was built over borrowed memory, which the imported input
tensor is.

A session keeps the state on the device when it can describe the device's
memory: the CPU provider, and a provider plugin that reports a device. A
built-in GPU provider keeps the state in host memory, as before.
`DepthPro2Config::state_memory` selects host memory explicitly, and the
`benchmark` example's `--host-state` option measures the difference.

## Depth output

The depth is the model's `depth_meters` output: 480x640 `f32` values, 1.2 MB.
The half-precision variants also declare it in single precision. It came back
through host memory with every provider. After ONNX Runtime's own copy from the
device, the values were copied five more times before an effect read them: into
a `Vec` in the child, into the slot, out of the slot into a `Vec` in the daemon,
into the depth map's shared storage, and into the effect pass's buffer on the
GPU.

### Through host memory

`DepthSession::infer_from` lends the caller the output where ONNX Runtime left
it, so the child writes the slot from it. The daemon reads the slot into shared
storage, which `DepthMap::from_shared` uses as it is. Three copies remain: into
the slot, out of the slot, and into the GPU. Every provider other than MIGraphX
uses this path, and MIGraphX uses it after a failure.

### On the GPU

With MIGraphX the depth stays on the GPU, in the same way as the input tensor.
HIP imports external memory and exports none, so Vulkan allocates the memory and
HIP imports it.

- `DepthBufferPool` in dp2-gpu allocates depth buffers in exported memory. A
  buffer is free when no `DepthMap` refers to it, and the pool has at most six.
  The memory is host-cached where the device has such a type, because an effect
  on the CPU reads it through the mapping.
- For each frame the estimator borrows a free buffer from the pool, which
  transfers the buffer to `VK_QUEUE_FAMILY_EXTERNAL`. The first time the child
  sees a buffer, the daemon passes the DMA-BUF with `BindOutput` under a number,
  and the child imports it with `hipImportExternalMemory`. A child imports at
  most eight.
- `Infer` gives the number. The child creates a tensor over the HIP pointer and
  passes it to ONNX Runtime as the preallocated `depth_meters` output, as
  `StreamState` passes the state tensors. It then calls `hipDeviceSynchronize`
  and replies. Vulkan and HIP share no fences, so the reply is what tells the
  daemon that the depth is complete.
- The pool takes the buffer back, and the estimator returns a `DepthMap` that
  refers to it through `dp2-core`'s `DeviceDepth` trait. A GPU pass reads the
  buffer where it is. The map has the model's input size, so the pass resizes it
  to the frame, and moves it first when it follows the scene's motion. The pass
  points the descriptor of its resampler, or of its motion pass, at the buffer,
  and neither a copy nor host memory is involved. Only a map that already has
  the frame's size and is used as it is gets copied, on the GPU with
  `vkCmdCopyBuffer`, because every descriptor set of a pass binds the
  frame-sized depth buffer. An effect on the CPU calls
  `DepthMap::values_meters`, which copies the values out of the buffer's mapping
  once for the map and its clones.
- Every failure leads back to the slot: a provider other than MIGraphX, a failed
  import, a failed run into the buffer, a pool with no free buffer, and a GPU
  that cannot transfer a buffer. After a failed import or run the session uses
  the slot from then on.

`ort` builds a tensor over foreign memory only as a borrowed `TensorRefMut`, and
`OutputSelector::preallocate` takes an owned tensor. `IoBinding::bind_output`
accepts the borrowed tensor, but `IoBinding::bind_input` would clone the
imported input tensor. `DeviceTensor::as_output` therefore calls
`CreateTensorWithDataAsOrtValue` through `ort::api` and wraps the result with
`Value::from_ptr`.

The new `unsafe` code is in four places: `DeviceTensor::as_output` in dp2-depth
and its call in `DepthSession::infer_into`; `ImportedTensor::output_tensor` and
`ImportedTensor::synchronize` beside the existing HIP calls in the child; the
Vulkan calls of `DepthBufferPool`; and `DepthBuffer::download`, which copies out
of the mapping through a raw pointer, because the child's process can write that
memory at any time.

The kernel maps an imported DMA-BUF writable for the compute process:
`import_obj_create` in `amdgpu_amdkfd_gpuvm.c` gives every import
`KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE`.

### Measurements on bonington

Measured on the Radeon 860M with kernel 7.3.5, RADV from Mesa 26.3.1, MIGraphX
2.19 and ONNX Runtime 1.31:

- `a_migraphx_child_writes_the_depth_into_the_daemons_gpu` in
  `crates/dp2/tests/inference_child.rs` passes. The depth in two buffers is
  within 10 µm of the depth from the slot, and `DepthMapPass` gives the same
  image from a buffer as from the same values uploaded from host memory, both at
  the map's size and at 1280x720, where its resampler reads the buffer.
- The `benchmark` example with `--child` runs the model in a `dp2 infer` child,
  as the daemon does. Over 30 frames of the half-precision streaming model, the
  mean relative difference from the CPU reference is 0.003183 with the depth on
  the GPU and through host memory, equal in every reported digit.
- The median frame took 36.5 to 37.1 ms with `--host-depth` and 36.0 to 36.6 ms
  with the depth on the GPU, over three runs of each. The saving of about 0.4 ms
  is smaller than the variation between runs. The benchmark does not time the
  upload into an effect pass, which the GPU path also removes.
- Reading a buffer's values in host memory takes 0.35 to 0.39 ms from cached
  memory, against 0.25 to 0.28 ms for a copy of a map in host memory. From
  uncached memory, which RADV lists first, the read took 6.3 ms.

## Unverified

- Whether AMD's MIGraphX plugin writes the preallocated state outputs and the
  preallocated depth output in place. If it allocates its own outputs, ONNX
  Runtime copies them into the preallocated tensors on the device, which still
  avoids host memory.
- How much time device state saves per frame on bonington.
- How much time the GPU path saves per frame. On bonington, a run with the
  full-precision model took 112 to 124 ms with either tensor, so the saving of
  about 1 ms was below the variation between runs.
- That the published WebGPU plugin wheels match the source, which has no
  importer. The finding comes from the source at the 1.27.1 release branch.
