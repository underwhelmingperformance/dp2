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
frame thread never sees an output buffer.

1. The effect's pass records its shader into its command buffer and submits it
   with a new fence, without waiting. The pass writes into a `GpuFrame` from its
   own frame pool, and returns the frame with a reference to the submission's
   fence. When the pass reads a `GpuFrame` from the importer, the fence also
   keeps that input frame until the submission finishes. A frame frees its
   buffer if it drops after its importer has gone. If the fence did not keep the
   input frame, the GPU could then read freed memory.
2. The frame thread hands the frame to the virtual camera's stream and returns
   to the next captured frame.
3. In its `process` callback, the PipeWire thread dequeues a buffer. If no
   buffer is free, because the consumer still has them all, it drops the frame.
   The newest frame wins, as it does today.
4. For a DMA-BUF buffer, the PipeWire thread submits a copy from the frame into
   the buffer's memory with an exportable fence, and records the frame in flight
   in the table with the buffer's identifier and generation. The copy is later
   in submission order than the effect, and the effect's command buffer ends
   with a barrier whose second scope includes later transfers on the queue, so
   the copy reads the finished frame without waiting on the CPU. For a memfd
   buffer, the PipeWire thread waits for the frame's fence, encodes the frame
   into the memfd's mapping and queues the buffer at once.
5. A waiter thread for each stream waits for the copy's fence and sends the
   PipeWire thread a command when it signals. `pipewire-rs` borrows the loop for
   each I/O source, so the stream cannot keep a `sync_file` source in its state.
6. The PipeWire thread checks the table. If the identifier still has the same
   generation, it queues the buffer. In every case it drops the frame in flight,
   which releases the frame and the copy's command buffer.

Submissions on one queue complete in order, so buffers reach the consumer in the
order of their frames.

Where the consumer supports PipeWire's explicit sync, a later change can queue
the buffer at once with an acquire point from the copy's fence. The ownership
rules stay the same, because the frame in flight still lives until the fence
signals.

A pass could write straight into the dequeued buffer and save the copy, but the
frame thread would then have to lease a buffer from the PipeWire thread for
every frame and rebind the pass's output for each buffer. The copy of a 640x480
frame is a single transfer command of 1.2 MB, and the frame from the pass also
gives the preview and memfd consumers a buffer that no consumer is reading.

### Submissions in flight

Each pass has one command buffer and keeps one submission in flight. Before it
writes the buffers that its shader reads, such as the depth map and the
settings, the pass waits for its previous submission. Frames arrive at the
camera's rate, so the previous submission has usually finished by then: on
bonington, a 1280x720 background blur at 30 frames per second occupies the frame
thread for 1.13 ms, against 3.65 ms for the pass and a CPU readback of its
output. A ring of command buffers and upload buffers would let a pass start a
frame while the previous one runs, which matters only when the GPU takes longer
than the interval between frames.

The fence of each submission is new and belongs to the frames that the
submission writes, so a frame can wait for its own submission from any thread
after the pass has moved on. Dropping the last reference to a fence before it
signals waits for the submission, for at most a second, before it releases the
objects that the fence keeps.

### Failures

- **The device is lost.** amdgpu signals a reset GPU's fences with an error.
  When a copy's fence signals with an error, the PipeWire thread discards the
  frame and reports the loss through the stream's existing error path. The stall
  timer below covers a driver that never signals.
- **A fence does not signal.** When the oldest frame in flight has waited for
  more than a second, the stream stops leasing buffers until the frame
  completes.
- **The device cannot export the memory.** When the device lacks
  `VK_EXT_external_memory_dma_buf` or `VK_KHR_external_fence_fd`, the stream
  offers memfds only and copies each finished frame into them.

### Shutdown

The PipeWire thread can close the stream as soon as it stops sending frames.
The waiter keeps each pending write and its buffer alive after the stream
closes. It releases them when the write finishes and exits once it has
processed all pending writes. Each write keeps a reference to the
`GpuContext`, so the device also stays alive until the write finishes.

### Preview

The preview reads the latest frame from the effect's pass. The frame comes from
the pass's own pool, so the preview never reads a buffer that a consumer has,
and reading it waits only for the effect's submission. The preview runs on its
own thread, so a consumer never waits for it.

## Consequences

- A consumer that accepts DMA-BUFs receives each frame from one GPU write into
  the memory that it maps.
- The frame thread no longer waits for the effect's submission, so effect time
  and inference time overlap. The status's effect time for a GPU effect is the
  time to record and submit it.
- `dp2-pipewire`'s output stream gains a buffer table, `add_buffer` and
  `remove_buffer` handlers, and a waiter thread. It needs `unsafe` code to fill
  the raw buffer data, like the capture stream's DMA-BUF access.
- `dp2-gpu` gains DMA-BUF export, fence export and a fence for each submission
  of a pass.

## Testing

- The buffer table and the frames in flight are plain Rust with a fake fence.
  Unit tests on every platform cover a buffer removed while its frame is in
  flight, a buffer removed and replaced before completion, a stalled fence, an
  already signalled fence and a failed fence. The PipeWire integration test
  closes a stream before releasing a pending write's fence and checks that
  the waiter releases the buffer afterwards.
- The `gpu-passes` check runs the passes under the validation layers with
  synchronisation validation. Its tests include consecutive frames through one
  pass and an effect whose imported input frame is dropped before the GPU has
  read it.
- lavapipe cannot export DMA-BUFs, so tests on hardware cover the export: they
  write a frame into an exported DMA-BUF and compare its contents with the
  frame. The `gpu-passes` check skips them, and the VM test covers the memfd
  fallback.
- The NixOS VM test's memory-only consumer reads the output and compares it with
  the CPU effects.
- bonington covers RADV, real fence timing and consumers such as OBS and GNOME
  Snapshot.

## Unverified

- Whether lavapipe's fences export a pending `sync_file`. lavapipe in Mesa
  26.1.8 has `VK_KHR_external_fence_fd`, but it exports `-1` for semaphores. The
  design handles `-1`, but the VM test would then not cover a pending fence.
- Which consumers, such as OBS, browsers and GNOME Snapshot, accept a linear
  DMA-BUF from a virtual camera, and which fall back to memfds. GStreamer's
  `pipewiresrc` maps the DMA-BUFs on bonington.
- Whether PipeWire can call `remove_buffer` for a buffer that dp2 has dequeued
  and not yet queued.
- Whether drivers other than amdgpu signal a lost device's fences, with or
  without an error.
- Whether every consumer maps a DMA-BUF whose size is rounded up beyond the
  frame, with the frame size in the chunk.
