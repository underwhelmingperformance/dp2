<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Motion-compensated depth

Status: in progress. `dp2-core` has the motion estimate and the warp on the CPU
(`LumaPyramid` and `MotionField`), and the first measurements are under
[Evaluation](#evaluation). The pipeline does not use them yet: the GPU pass, the
filling of uncertain areas, the status fields and the setting are still to do.
This note extends [gpu-frame-path.md](gpu-frame-path.md) and
[inference-process.md](inference-process.md).

## Context

The pipeline processes every camera frame, at 30 frames per second on the
machines measured so far, but the depth model is slower. It runs asynchronously,
and each frame uses the newest finished depth map (`Pipeline::depth_for` in
`dp2-core`). On bonington, Depth Pro 2 Small takes about 48 ms with MIGraphX,
170 to 250 ms with WebGPU on the Radeon 860M, and 175 to 190 ms with OpenVINO on
the CPU. A depth map is therefore one to seven frames older than the frame that
uses it, and `depth_age_ms` in the status reports by how much.

The age shows when something moves. Background blur and background replacement
cut along the edge of the person, so with a stale depth map the cut stays where
the person was: a sharp band of background next to the person and a blurred band
across them. The faster the motion and the slower the model, the wider the
bands.

No version of Depth Pro 2 can run at 30 frames per second on a CPU or an
integrated GPU. The effects can still use depth that matches each frame, if the
pipeline moves the latest depth map along with the image between inferences.

## Proposal

For every frame, estimate the motion between the frame that the latest depth map
describes (the reference frame) and the current frame, and warp the depth map by
it. Effects receive the warped map. When the next inference finishes, its frame
becomes the new reference.

### Motion estimation

- A new pass in `dp2-gpu` estimates dense optical flow from the current frame to
  the reference frame on the luma channel, downscaled to 320 pixels wide. It
  uses a coarse-to-fine pyramid, so displacements of tens of pixels between the
  two frames are still found when the reference is seven frames old.
- The flow is always measured against the reference frame directly, not chained
  from frame to frame, so errors do not accumulate between inferences.
- When the pipeline submits a frame for inference, the pass builds that frame's
  luma pyramid on the GPU and keeps it until the estimator returns a map for a
  later frame. The pipeline already records which frame each map describes
  (`CompletedDepth::sequence`).
- Each flow vector has a confidence, from the matching error between the two
  frames at the vector's endpoints.

### Warping

- Warp backwards: for each pixel of the current frame, sample the depth map at
  the position where the flow says that pixel was in the reference frame. Every
  output pixel gets a value, so the map has no holes.
- Where the confidence is low (disocclusions, motion blur, new objects), fill
  from the neighbouring depth that the current frame's luma most resembles, a
  joint bilateral fill guided by the current frame.
- The warp runs in the same submission as the effect, before it, so it adds no
  readback and no extra synchronisation. Its output is a GPU depth map in the
  same form that `DepthInput` already takes.

### Costs and limits

- Budget: under 1.5 ms of GPU time per frame on the Radeon 860M at 720p, which
  leaves the frame within its 33 ms with the effects. To be measured.
- On the CPU path (no Vulkan device), the pipeline keeps today's behaviour.
- Warping cannot invent depth for a region that the reference frame never saw,
  such as a hand entering the frame. The fill uses neighbouring depth there
  until the next inference. Large or very fast motion still shows, but in a
  narrower band and for less time than now.

### Status and control

- `PipelineStatus` reports whether the current depth map is warped and its
  reference age, next to `depth_age_ms`.
- A setting turns motion compensation off, for comparison and as a fallback if a
  driver mishandles the pass.

## Evaluation

The question is whether a warped map is closer to the depth of the current frame
than the stale map is.

- Reference: run the model on every frame of a recorded clip offline, so each
  frame has its own depth map. Compare, for model rates of 20, 10 and 5 frames
  per second, the stale map and the warped map with the current frame's own map:
  mean relative depth error overall, and in a band around depth edges, where the
  effects cut.
- Clips: imported videos and the test camera only. Frames from real cameras stay
  in memory and are never recorded, and footage of people is not saved.
  Evaluation clips therefore need moving subjects that are not people, or
  synthetic scenes with known depth.
- Live: a run on bonington's camera with background blur, judged by eye during
  fast movement, with only the metrics kept.

### First results

`cargo run --release -p dp2 --example motion` makes the offline comparison. On
the first 60 frames of `testdata/flower.webm` at 640×480, with Depth Pro 2 Small
on the CPU, the mean relative difference from each frame's own depth map is:

| Frames between two maps | Stale map, near edges | Moved map, near edges | Stale map, all pixels | Moved map, all pixels |
| ----------------------- | --------------------- | --------------------- | --------------------- | --------------------- |
| 2                       | 5.9%                  | 4.6%                  | 4.2%                  | 3.9%                  |
| 3                       | 8.4%                  | 5.9%                  | 5.7%                  | 5.1%                  |
| 6                       | 14.2%                 | 8.1%                  | 8.3%                  | 6.7%                  |

"Near edges" covers the pixels within eight pixels of a place where neighbouring
depths differ by more than 10%, which is a quarter of this clip. The moved map
is closer to the frame's own map in every case, and the gain grows with the age
of the map: the difference near edges falls by a fifth with two frames between
maps and by two fifths with six.

The numbers come from one clip, and they include the model's own variation from
frame to frame, which no warp removes. The estimate is the plain one that this
note describes, without the fill of uncertain areas. On one CPU thread it takes
25 ms for a frame, which is too slow for the CPU path as it is.

## Testing

- The flow and warp passes get parity tests against CPU implementations on
  lavapipe in `gpu-passes`, as the other passes do: a known translation and a
  known rotation of a synthetic depth scene recover the moved depth within a
  tolerance, and a disocclusion is filled from the matching side.
- A pipeline test with a fake estimator checks that the reference follows the
  map's frame and that the warp switches off without a GPU.

## Alternatives

- Interpolating between two depth maps needs the next map before showing a
  frame, which adds the inference time to the latency. Warping the latest map
  adds none.
- Using motion vectors from the camera's encoder: only MJPEG and raw formats
  arrive, and neither contains motion vectors.
- A smaller, faster depth model would raise the model rate but lower quality on
  every machine, including those that already run Depth Pro 2 fast enough.
