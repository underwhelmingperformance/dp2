<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Previews that stay on the GPU

Status: accepted. This note extends [the GPU frame path][frame path] and [the
GPU output buffer design][output buffers].

[frame path]: gpu-frame-path.md
[output buffers]: gpu-output-buffers.md

## Preview streams

A continuing `WatchPreview` call can specify `stream: true`. Once a frame is
available, the reply includes the PipeWire node's object serial and the frame
dimensions. The daemon sends another reply when the node changes or the preview
becomes unavailable. The stream uses the stage's 640-pixel thumbnail size. Calls
without a stream request still receive base64 RGBA frames and can specify a
maximum width.

Watchers share one PipeWire stream per stage. The node exists while the stage
has frames and at least one watcher follows the stream. A continuing watch of
the input stage uses the same input lease as a byte watch, so an input preview
can open the source while the virtual camera is off.

A GPU effect makes the output stage's thumbnail in the same submission as the
output frame, but only while a client follows the output preview, as a stream or
as bytes. While nothing follows it, the effects render no thumbnail. A single
`GetPreview` does not count as following: when the newest frame has no
thumbnail, the daemon reads the whole frame and scales it down on the CPU.

The node has media class `Stream/Output/Video`. Camera discovery uses
`Video/Source`, and a preview consumer links to the node by serial.

### Buffers

The stream uses the virtual camera's buffer allocator and fence waiter. The node
offers packed RGBA, BGRA, RGB and BGR. When Vulkan can export DMA-BUFs, the node
offers these layouts with the linear DRM modifier. The thumbnail pass writes
directly into a DMA-BUF when the source and destination layouts match. When the
layouts differ, the GPU packs the preview into the DMA-BUF. A frame that already
matches the preview's dimensions and layout can be copied directly. The PipeWire
thread queues the buffer after the fence signals.

The daemon creates a dedicated allocation for each `add_buffer` callback. On
`remove_buffer`, it drops the buffer table's reference, so the PipeWire thread
can no longer acquire that allocation for another write. A GPU write already
submitted may finish after removal. The producer dequeued the buffer before
submitting the write and had yet to send that frame to the consumer. The waiter
keeps the memory alive until the write completes. The completion is `Removed`,
even if PipeWire has added another buffer at the same address.

The node also offers shared memory. With that format it allocates memfds and
writes the preview into them. When the importer or effect already produced a GPU
thumbnail, the daemon reads that thumbnail for the memfd.

### The settings app

The app follows the preview for the visible page with
`pipewiresrc ! gtk4paintablesink`. The sink exposes a `GdkPaintable`, which the
preview displays in a `GtkPicture`. When it receives a DMA-BUF, the sink builds
a `GdkDmabufTexture` and GTK imports the buffer. The settings package includes
the PipeWire and GTK 4 GStreamer plugins. If the app cannot open a preview
stream, it logs the error and follows the byte preview for that stage.

### The Shell extension

The packaged extension loads `Dp2.PreviewStream` through a typelib. The module
uses the Cogl ABI of the packaged Shell. It connects by node serial on the
Shell's GLib main context. For each DMA-BUF, it imports an EGLImage and caches
the Cogl texture until PipeWire removes the buffer. When the actor switches
textures, an EGL fence delays returning the previous buffer until Cogl has
finished sampling it.

An EGL import can keep a DMA-BUF alive after the daemon's stream removes its
buffer. Any replacement buffer has a fresh allocation. PipeWire can also remove
a buffer from the Shell's input stream while keeping the daemon's output pool.
The two `pw_stream` endpoints negotiate `SPA_META_Busy`. [PipeWire's input
stream][PipeWire stream] keeps the busy count of a buffer that the module still
has dequeued when the pool clears. The daemon's output stream cannot dequeue
that allocation again while its busy count is non-zero.

[PipeWire stream]:
  https://github.com/PipeWire/pipewire/blob/1.6.6/src/pipewire/stream.c

For shared-memory buffers the module uploads pixels into a reused Cogl texture.
If the module or stream fails, the extension logs the reason and follows the
288-pixel Varlink byte preview while the menu stays open.

## Verification

- The DMA-BUF capture VM compares three PipeWire frames with the Varlink byte
  preview for each stage. lavapipe exercises the memfd path.
- On Bonington, WirePlumber 0.5.14 linked to a synthetic `Stream/Output/Video`
  node by serial. With the pinned GStreamer plugins, GTK 4.24 selected its
  Vulkan renderer and imported the test stream's linear DMA-BUFs through RADV.
  The trace showed CPU mappings at buffer registration and successful DRM PRIME
  imports during rendering.
- In a GNOME VM, WirePlumber 0.5.19 linked the same class of node by serial and
  the GTK sink received all 60 system-memory frames.
