<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Motion-compensated depth

Status: implemented for the effects on the GPU and on the CPU, as
[What was built](#what-was-built) describes. The fill of uncertain areas was
measured and left out. This note extends [gpu-frame-path.md](gpu-frame-path.md)
and [inference-process.md](inference-process.md).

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

## What was built

The estimate and the warp exist twice, with the same arithmetic: `LumaPyramid`
and `MotionField` in `dp2-core` on the CPU, and `MotionCompensator` in `dp2-gpu`
as compute shaders. The tests compare the two on lavapipe. The estimate is in
whole numbers, so both give the same vectors.

- The finest pyramid level is the frame reduced by a whole factor to at most 320
  samples wide. Up to three more levels each have half the size.
- The search compares five by five windows by their sum of absolute differences.
  It looks two samples around zero motion on the coarsest level and one sample
  around the coarser level's vector on each finer level, so with four levels it
  finds movements of up to 23 samples, which is 7% of the frame's width. A
  candidate away from the prediction costs a little more, which keeps the
  prediction in areas without texture.
- After each level, every vector is replaced by the median of the three by three
  vectors around it. A finer level corrects a vector by one sample only, so it
  cannot recover from a larger error of the level before it.
- The warp reads the depth map at the position that each vector points to. It
  works at the map's own size, and the existing resize to the frame follows.

The pipeline records in each depth map which frame it describes
(`DepthMap::frame_sequence`). Each effect pass on the GPU keeps the pyramids of
the last 32 frames, so it finds the pyramid of the map's frame by its sequence
number and needs no notice of which frames the pipeline submitted. For a map
whose frame is older than that, the pass leaves the map where it is. The values
that a pass derives from a whole depth map, such as the subject's depth, are
computed when the map changes and kept while it only moves.

On a Radeon 860M at 1280×720, a background blur with a 640×480 depth map takes
2.0 ms of GPU time without motion compensation and 2.6 ms with it.

An effect that runs on the CPU moves its depth map too. `DepthFollower` in
`dp2-core` keeps the pyramids of the last 32 frames, as the GPU pass does, and
the effect's wrapper in `dp2-gpu` calls it for every frame that the CPU
implementation handles. The search reads windows inside the plane without
clamping, gives up on a candidate once it cannot beat the best one, and splits
each large level over up to four threads, none of which changes a vector. For a
640×480 frame, the pyramid, the estimate and the warp together take 7 to 12 ms
on the test machine's processor while it runs other work, against 25 ms on one
thread before. That is a large share of a frame's 33 ms, so on a machine that
also runs the model on the CPU the setting is the first thing to turn off when
frames arrive late.

Differences from the proposal:

- The vectors have no confidence, and uncertain areas are not filled. Every
  value of the moved map comes from the map.
  [The fill was measured](#the-fill-of-uncertain-areas) and did not help.
- The depth map visualiser uses each map as it is, because its pass has no frame
  to follow.
- The status reports whether motion compensation is on (`motion_compensation`),
  and not whether the depth of a particular frame was moved.

The setting is on by default. `SetMotionCompensation` and
`dp2 set-motion-compensation on|off` change it while the daemon runs, the
settings application has a switch for it, and the daemon saves it with the other
remembered choices. `dp2 run --motion-compensation on|off` decides it for one
start of the daemon.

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
frame to frame, which no warp removes. Nobody has yet judged the result by eye
on a camera during fast movement, which the list above asks for.

### The fill of uncertain areas

The proposal fills the areas where the estimate is uncertain from neighbouring
depth. A prototype on the CPU marked a sample as uncertain when its window
differs from the window that its vector points to by more than a threshold, and
replaced the depth there in one of two ways: with the mean of the certain depths
around it, weighted by how close their brightness is to the sample's, or with
the farthest certain depth around it, because an area that movement reveals is
usually background.

On the same clip, with six frames between maps, the moved map differs from each
frame's own map by 8.1% near edges. The weighted mean gives 8.1% to 10.0%,
depending on the threshold and on the radius of three or six samples, and the
farthest depth gives 8.3% to 19.3%. With three frames between maps the weighted
mean gives 5.9% to 7.1% against 5.9%. Neither fill is better than the plain warp
at any setting, and a stricter threshold makes both worse, because the depth
that the warp brings to such a sample is more often right than the depth of its
neighbours. The fill was therefore not built into the passes.

## Testing

- The flow and warp passes get parity tests against CPU implementations on
  lavapipe in `gpu-passes`, as the other passes do: a known translation and a
  known rotation of a synthetic depth scene recover the moved depth within a
  tolerance.
- A pipeline test with a fake estimator checks that the reference follows the
  map's frame, and a test of the effect wrapper checks that an effect on the CPU
  moves its map as `MotionField` does.

## Alternatives

- Interpolating between two depth maps needs the next map before showing a
  frame, which adds the inference time to the latency. Warping the latest map
  adds none.
- Using motion vectors from the camera's encoder: only MJPEG and raw formats
  arrive, and neither contains motion vectors.
- A smaller, faster depth model would raise the model rate but lower quality on
  every machine, including those that already run Depth Pro 2 fast enough.
