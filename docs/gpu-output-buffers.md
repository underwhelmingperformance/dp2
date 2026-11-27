<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# GPU output buffers

Status: accepted. This note extends the output section of
[gpu-frame-path.md](gpu-frame-path.md).

## Context

An effect's shader writes each output frame into a `GpuFrame`, a host-visible
Vulkan buffer from `dp2-gpu`'s frame pool. The frame thread waits for every
submission to finish: `Submission::run` waits on its fence before it returns.
The virtual camera's stream then copies the finished frame into a buffer that
PipeWire allocated, in its `process` callback on the PipeWire thread.

The frame path's design removes that copy. dp2 connects the stream with
`ALLOC_BUFFERS`, allocates each buffer as Vulkan memory exported as a linear
DMA-BUF, and the GPU writes the frame straight into the memory that the consumer
maps. Two problems follow:

- PipeWire decides when a buffer stops existing. It calls `remove_buffer` on the
  PipeWire thread when the format changes, when the last consumer leaves, and
  when the stream closes, possibly while the GPU is writing into that buffer.
- The frame thread should not wait for the GPU before it starts on the next
  frame, so the submission that writes a buffer finishes after the frame thread
  has moved on. Something else has to notice that it has finished, queue the
  buffer, and release what the submission used.

The rules below decide who owns each object until the GPU has finished with it.

## Decision

### Output buffers

One `OutputBuffer` exists for each PipeWire buffer. It contains a `VkBuffer`,
the host-visible `VkDeviceMemory` bound to it, and that memory exported as a
DMA-BUF with `VK_EXT_external_memory_dma_buf`. The buffer is linear, so the
stream offers it with `DRM_FORMAT_MOD_LINEAR`, and a consumer can import it or
map it.

The stream creates an `OutputBuffer` in `add_buffer` and fills the buffer's data
with the DMA-BUF, as PipeWire's `video-src-alloc` example does with a memfd.
`OutputBuffer` is reference-counted. When the last reference drops, it closes
the DMA-BUF and destroys the Vulkan objects.

A consumer that accepts only memory negotiates `SPA_DATA_MemFd`. The stream then
allocates memfds, and the frame thread copies each finished frame into the
memfd's mapping on the CPU, as before this design.

dp2 first imported a memfd's mapping into Vulkan with
`VK_EXT_external_memory_host`, so the same memfd could serve every consumer.
RADV rejects such an import with `VK_ERROR_INVALID_EXTERNAL_HANDLE`: amdgpu
imports host memory through userptr, which as far as dp2 can tell accepts only
anonymous memory, and a memfd's pages are shared memory. lavapipe accepts the
import.

Two places keep references:

- the stream's buffer table, from `add_buffer` until `remove_buffer`;
- a frame in flight, from the submission that writes the buffer until that
  submission's fence signals.

`remove_buffer` removes the table's reference only. PipeWire no longer uses the
buffer after that call, and the frame in flight keeps the mapping and the
imported memory alive until the GPU has finished writing. The frame is then
discarded. The GPU therefore never writes into unmapped memory, and the PipeWire
thread never waits for the GPU.

Each table entry has a generation number, which increases whenever PipeWire adds
a buffer. A frame in flight records the generation of its buffer, so a completed
frame for a buffer that PipeWire has since removed and replaced is discarded
too.

### A frame's journey

The PipeWire thread owns the buffer table and the raw `pw_buffer` pointers. The
frame thread sees only `OutputBuffer` references and table identifiers.

1. The frame thread asks the PipeWire thread for a buffer. The PipeWire thread
   dequeues one and hands over its identifier, its generation and a reference to
   its `OutputBuffer`. If no buffer is free, because the consumer still has them
   all, the frame thread skips the output for this frame. The newest frame wins,
   as it does today.
2. The frame thread records the effect into a command buffer from a ring of
   submission slots, submits it with a fence, and exports the fence as a
   `sync_file` through `VK_KHR_external_fence_fd`.
3. The frame thread sends the PipeWire thread a frame in flight: the identifier,
   the generation, the `sync_file`, and references to everything that the
   submission reads or writes. That includes the `OutputBuffer`, the input
   frame, the depth buffer and the submission slot.
4. The PipeWire thread adds the `sync_file` to its loop with `add_io`. A
   `sync_file` becomes readable when its fence signals.
5. When it becomes readable, the PipeWire thread checks the table. If the
   identifier still has the same generation, it queues the buffer. In every case
   it drops the frame in flight, which releases the input frame, the depth
   buffer and the slot.

A `sync_file` of `-1` means that the fence had already signalled when it was
exported. The PipeWire thread handles that frame at once. Submissions on one
queue complete in order, so buffers reach the consumer in the order of their
frames.

Where the consumer supports PipeWire's explicit sync, a later change can queue
the buffer at once with an acquire point from the same fence. The ownership
rules stay the same, because the frame in flight still lives until the fence
signals.

### Submission slots

A slot contains a command buffer, its pool, its descriptor sets and its fence.
The ring has one slot per output buffer, plus one. When a frame in flight drops,
its slot returns to the ring. The fence has signalled by then, so the frame
thread can reset the fence and record into the slot again without waiting. If
the ring is empty, the frame thread skips the output for this frame, as it does
when no buffer is free.

### Failures

- **The device is lost.** amdgpu signals a reset GPU's fences with an error.
  When a `sync_file` signals with an error, the PipeWire thread discards the
  frame and reports the loss through the stream's existing error path. The stall
  timer below covers a driver that never signals.
- **A fence does not signal.** The stream keeps a timer on its loop for the
  oldest frame in flight. After one second it logs the stall and stops leasing
  buffers until the frame completes.
- **The device cannot export the memory.** When the device lacks
  `VK_EXT_external_memory_dma_buf` or `VK_KHR_external_fence_fd`, the stream
  offers memfds only and copies each finished frame into them.

### Shutdown

Dropping a frame in flight before its fence signals waits on the fence, with a
timeout, before releasing anything. The PipeWire thread drops its frames in
flight when a stream closes and when its loop ends, so closing a stream can
block the PipeWire thread for at most the remaining GPU time of those frames.
Every frame in flight also keeps a reference to the `GpuContext`, so the device
outlives them.

### Preview

The preview needs a CPU copy of the output. While a client watches the output
preview, the frame thread adds a downsampled copy into a small `GpuFrame` to the
same submission, and the preview reads that frame after the fence signals. A
consumer then never waits for the preview, and the preview never reads a buffer
that a consumer has.

## Consequences

- A consumer that accepts DMA-BUFs receives each frame from one GPU write into
  the memory that it maps.
- The frame thread no longer waits for the effect's submission, so effect time
  and inference time overlap.
- `dp2-pipewire`'s output stream gains a buffer table, `add_buffer` and
  `remove_buffer` handlers, and `sync_file` sources on its loop. It needs
  `unsafe` code to fill the raw buffer data, like the capture stream's DMA-BUF
  access.
- `dp2-gpu` gains DMA-BUF export, fence export and the slot ring.

## Testing

- The buffer table and the frames in flight are plain Rust with a fake fence and
  a fake loop. Unit tests on every platform cover a buffer removed while its
  frame is in flight, a buffer removed and replaced before completion, an empty
  ring, an already signalled fence, a failed fence and shutdown with frames in
  flight.
- The `gpu-passes` check exports a DMA-BUF on lavapipe under the validation
  layers, writes a frame into it, and compares the DMA-BUF's contents with the
  frame.
- The NixOS VM test's memory-only consumer reads the output and compares it with
  the CPU effects.
- bonington covers RADV, real fence timing and consumers such as OBS and GNOME
  Snapshot.

## Unverified

- Whether lavapipe's fences export a pending `sync_file`. lavapipe in Mesa
  26.1.8 has `VK_KHR_external_fence_fd`, but it exports `-1` for semaphores. The
  design handles `-1`, but the VM test would then not cover a pending fence.
- Whether lavapipe exports host-visible memory as a DMA-BUF that a consumer can
  map, so the VM test can cover the DMA-BUF path.
- Which consumers, such as OBS, browsers and GNOME Snapshot, accept a linear
  DMA-BUF from a virtual camera, and which fall back to memfds.
- Whether PipeWire can call `remove_buffer` for a buffer that dp2 has dequeued
  and not yet queued.
- Whether drivers other than amdgpu signal a lost device's fences, with or
  without an error.
- Whether every consumer maps a DMA-BUF whose size is rounded up beyond the
  frame, with the frame size in the chunk.
