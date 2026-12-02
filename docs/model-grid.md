<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Model grid

Status: accepted and implemented.

## Context

The Depth Pro 2 models are exported for an input of 640x480 pixels. The model
divides its input into patches of 16 pixels, so it works on a grid of 30 rows of
40 patches: 1200 tokens for each frame.

Most cameras deliver 16:9 frames. `dp2` resized every frame to 640x480, which
squeezed a 16:9 picture horizontally, and the model spent a quarter of its
tokens on vertical resolution that the picture does not have. The time of an
inference follows the number of tokens. On the Radeon 860M the streaming model
took 36 ms, which is 27 depth maps per second, and a profile of the compiled
model showed no single slow operator: the attention layers, the MLP layers and
the linear layers each take their share, and all of them shrink with the token
count.

## What depends on the grid

A graph depends on its grid in four places:

- **Position tables.** The graphs rotate their attention keys and queries by
  angles that depend on each patch's position. The cosines and sines are
  constants with one row for each patch. They follow the formula of
  [DINOv3][dinov3]: the centre of each patch has a coordinate from -1 to 1 along
  the longer side of the grid, the shorter side uses the same scale, and an
  angle is a coordinate times a full turn divided by one of 16 periods from 1 to
  100 in a geometric series. A row has the angles of the vertical coordinate,
  then those of the horizontal coordinate, and then both again. This formula
  reproduces the stored tables to 6e-7, which is single-precision rounding.
- **Shape constants.** Some `Reshape`, `Expand` and `Slice` nodes read constants
  that contain the number of tokens of one frame (1200), of one frame with its
  five extra tokens (1205), of the four frames of a streaming graph's state
  (4800 and 4805), or the grid itself (30 by 40).
- **The width.** The graph computes `depth = f_px / (640 × inverse depth)`, with
  the input's width as a constant.
- **Sizes.** The pixel input, the depth output and a streaming graph's state
  tensors have fixed sizes.

The graphs have no `Resize` nodes, and their convolutional head scales with its
input. The head halves the grid once and doubles it again before it adds the two
results, so a grid needs an even number of rows and of columns.

[dinov3]: https://github.com/facebookresearch/dinov3

## The rewrite

`Model::to_patch_grid` in `dp2-graph` returns a copy of a model for another
grid, with all four places changed, and `dp2-graph patch-grid` runs it from the
command line. It works on single-precision and half-precision graphs.

The rewrite recognises a graph before it changes it. It finds the patch
embedding, computes the position tables for the graph's own grid, and replaces a
table only when the computed table matches the stored one. A constant with one
row for each patch that matches neither table is an error. So is a graph in
which the rewrite cannot trace the depth back to the focal length and the width.
`dp2` then keeps the exported grid.

## Choosing a grid

`PatchGrid::fitted` chooses the grid for frames of a size:

- The longer side keeps the exported number of patches, which is 40.
- The shorter side gets the even number of patches that is nearest to the
  frames' shape, and the lower one of two that are equally near.
- A grid that would have more patches than the export is smaller along both
  sides.

| Frames               | Grid (rows by columns) | Model input | Tokens |
| -------------------- | ---------------------- | ----------- | ------ |
| 4:3, such as 640x480 | 30 by 40               | 640x480     | 1200   |
| 16:9                 | 22 by 40               | 640x352     | 880    |
| 16:10                | 24 by 40               | 640x384     | 960    |
| 21:9                 | 16 by 40               | 640x256     | 640    |
| 9:16, portrait       | 40 by 22               | 352x640     | 880    |
| 1:1                  | 34 by 34               | 544x544     | 1156   |

The rule never asks for more tokens than the export, because the depth drifts on
a larger grid: at 26 rows of 46 its scale was 16 % off.

## Where the rewrite runs

The inference child rewrites the model when it loads it, as
[inference-process.md](inference-process.md) describes the child:

- `Load` says whether to fit the grid and, when the daemon knows it, the size of
  the frames. The child reads the model's grid. When the frames need another
  grid, the child writes the rewritten model into a memfd and loads that. The
  reply reports the exported grid. A model that the child cannot rewrite loads
  as it is.
- The estimator tells its session the size of the frames whenever that size
  changes (`TensorSession::fit`). `SupervisedSession` computes the grid for the
  new size from the exported grid, and starts a new child only when the grid
  differs. The interfaces show the restart as a model that is loading.
- A model loads when a frame first needs depth. `ModelControl::load_selected`
  passes that frame's size to the model manager, which puts it into the
  configuration of the load, so the first child already has the right grid.
- MIGraphX compiles each grid once, which takes about a minute, and keeps the
  result in the compiled model cache.

A session in the daemon's own process keeps the exported grid. The
half-precision variant of a model is made and checked at the exported grid, and
the child rewrites the file that it receives, variant or original.

`dp2 run --model-grid exported` (or `DP2_MODEL_GRID=exported`) keeps the
exported grid for every camera.

## Measurements on bonington

Measured on the Radeon 860M with the model in a `dp2 infer` child on MIGraphX,
in half precision, with the `benchmark` example and the depth left on the GPU.
Each entry is the median time of an estimate.

| Model         | 30 by 40 (exported) | 22 by 40 (16:9) | 18 by 32 |
| ------------- | ------------------- | --------------- | -------- |
| Streaming     | 36.0 to 37.1 ms     | 23.0 to 23.2 ms | 15.7 ms  |
| Non-streaming | 28.3 ms             | 19.3 ms         |          |

In a later session on a busier machine, with frames of 1280x720 and the child
rewriting the model itself, the streaming model took 25.5 and 25.8 ms with the
fitted grid and 41.1 ms with `--exported-grid`.

The depth changes with the grid. On four frames of `testdata/flower.webm`, on
the CPU in single precision, against the depth of the exported grid:

| Grid               | Scale | Mean difference after the scale | Within a factor of 1.25 |
| ------------------ | ----- | ------------------------------- | ----------------------- |
| 30 by 40, computed | 1.00  | 0.0 %                           | 100 %                   |
| 22 by 40           | 1.05  | 5.7 %                           | 97 %                    |
| 20 by 36           | 1.07  | 8.3 %                           | 90 %                    |
| 18 by 32           | 1.06  | 9.1 %                           | 92 %                    |
| 24 by 32 (4:3)     | 0.93  | 6.9 %                           | 92 %                    |

The exported grid sees these 16:9 frames squeezed, so it is not a neutral
reference, and the frames have no ground truth. The depth maps have the same
structure, with softer edges on the smaller grids.

## Tests

- `dp2-graph`'s unit tests rewrite a small graph that has all four places, and
  check the refusals and the choice of grid.
- `a_model_rewritten_for_another_grid_and_back_gives_the_recorded_depth` in
  `crates/dp2-depth/tests/onnx_model.rs` rewrites Depth Pro 2 Small for 22 rows
  of 40 and back, and runs both models at the 16:9 grid.
- `a_supervised_session_fits_the_models_grid_to_the_shape_of_the_frames` in
  `crates/dp2/tests/inference_child.rs` gives a session 4:3 and 16:9 frames in
  turn.

## Unverified

- How the depth at a fitted grid compares with ground truth. The comparison
  above is with the model's own depth at the exported grid.
- How the depth looks on a live camera.
- Whether a smaller grid, such as 18 rows of 32, is worth offering as a setting
  for slower machines.
