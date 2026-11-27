<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Previews that stay on the GPU

Status: proposed. This note extends [gpu-frame-path.md](gpu-frame-path.md) and
[gpu-output-buffers.md](gpu-output-buffers.md).

## Context

The settings app and the Shell extension show live previews of the input and the
output. A client calls `WatchPreview` with a stage and a width, and the daemon
replies with each new frame as base64-encoded RGBA in a Varlink message.

Since the effect passes write a 640-pixel thumbnail in their own submission, the
daemon reads back only that thumbnail: 0.29 ms for the extension's 288-pixel
preview of a 1280x720 frame on bonington, and 0.56 ms for the settings app's
640-pixel preview. The pixels still reach the CPU three times after that:

- the daemon encodes them as base64 and writes them to the socket;
- the client decodes the base64 into a byte array;
- the client uploads the bytes to a texture, which the compositor or GTK's
  renderer copies back to the GPU.

At 30 frames per second and 640x360, each client moves about 28 MB a second
through those copies, and the settings app runs them on its main thread.

## Proposal

Publish each stage that a client previews as a PipeWire video stream whose
buffers are DMA-BUFs, and let clients that can display a DMA-BUF read that
stream.

### The daemon

- `WatchPreview` gains an argument that asks for a stream. The reply contains
  the stream's PipeWire node serial and size, not pixels. The stream exists
  while at least one client follows such a reply, which is the same lease that
  keeps the input open for a preview today.
- The stream is an output stream with `ALLOC_BUFFERS`, as the virtual camera's
  is, with thumbnail-sized buffers exported from Vulkan as linear DMA-BUFs. The
  thumbnail pass writes into one of those buffers directly, and the stream
  queues it when the submission's fence signals, as `gpu-output-buffers.md`
  describes for the virtual camera.
- The node does not have `media.class` `Video/Source`, so camera pickers,
  portals and WirePlumber's camera policy do not offer it as a camera. It is a
  stream node that a client links to by serial.
- The input stage needs a thumbnail too. The importer's submission writes it, as
  the effect passes write the output's.

### The settings app

GTK 4.14 and later display a DMA-BUF through `GdkDmabufTextureBuilder` without a
copy. The settings app can either read the stream through GStreamer's
`pipewiresrc` and `gtk4paintablesink`, which imports DMA-BUFs into a
`GdkPaintable`, or read it with pipewire-rs and build each texture itself. The
first needs no `unsafe` code and adds the GStreamer GTK 4 plugin as a runtime
dependency. The second keeps the frame path in dp2's own code. With either, the
pixels go from the daemon's thumbnail pass to GTK's renderer without reaching
the CPU.

### The Shell extension

GNOME Shell's JavaScript API has no way to make a texture from a DMA-BUF: St and
Clutter take pixel data. The extension keeps the Varlink previews, which are
small (288 pixels wide) and already read back only the thumbnail.

## Alternatives

- **DMA-BUFs over Varlink.** The Varlink socket can pass file descriptors, so
  the daemon could send each frame's DMA-BUF and a `sync_file`. The client would
  then have to return buffers when it has displayed them, and the daemon would
  need a buffer pool per client. PipeWire already provides that pool, format
  negotiation and the release of buffers.
- **Shared memory over Varlink.** A memfd per client avoids the base64 and the
  socket copies but still reaches the CPU, so it does not meet the goal.

## Consequences

- A second output stream for each previewed stage, with the buffer table and
  waiter thread of the virtual camera's stream.
- `WatchPreview` keeps its byte replies for the extension and for clients that
  cannot import DMA-BUFs. A client that reads the stream on a GPU that cannot
  import the daemon's DMA-BUFs negotiates memfds, as the virtual camera's
  consumers do.
- The settings app's preview depends on PipeWire access, which it has already,
  because the portal grants camera access through PipeWire.

## Testing

- The VM test links `pipewiresrc` to a preview stream and checks the frames
  against the Varlink preview of the same stage. lavapipe cannot export
  DMA-BUFs, so the VM covers the memfd fallback.
- bonington covers DMA-BUF previews in the settings app.

## Unverified

- Whether `gtk4paintablesink` in nixpkgs imports DMA-BUFs from `pipewiresrc`
  without a copy on RADV.
- Whether WirePlumber links a stream node that is not a `Video/Source` when a
  client asks for it by serial.
