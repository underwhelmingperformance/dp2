<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Inference tensors

Status: proposed. This note extends the tensors section of
[inference-process.md](inference-process.md).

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

## Recommendation

Change nothing now. The copies cost under 2 % of a frame with the fastest
backend, and neither zero-copy route works on dp2's machines without `unsafe`
code that rests on unverified driver behaviour.

Revisit when one of these happens:

- AMD's MIGraphX plugin imports opaque file descriptors on Linux. Then declare
  the interop table through `ort::sys` and pass the preprocessed tensor as
  Vulkan memory with a timeline semaphore.
- A faster backend makes the copies a larger share of a frame. Then map the
  memfds.

## Unverified

- Whether HIP imports RADV's opaque file descriptors on gfx1152.
- That the published WebGPU plugin wheels match the source, which has no
  importer. The finding comes from the source at the 1.27.1 release branch.
