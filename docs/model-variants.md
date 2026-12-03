<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Model variants

Status: accepted.

## Context

`dp2` runs the ONNX file that it downloads, unchanged. Some backends run much
faster on a modified copy. On a Radeon 860M, Depth Pro 2 Small at 640×480 takes
141 ms per frame with MIGraphX in single precision and 50 ms in half precision,
against 202 ms with OpenVINO on the CPU.

A naive half-precision copy does not work, though. In the first transformer
block, the attention logits reach 2.2 million, beyond half precision's largest
value of 65504, while every other activation stays below 3500. A runtime that
computes that block in half precision produces infinities, and the Softmax turns
them into NaN everywhere. Keeping that block's query-key `MatMul` and `Softmax`
in single precision gives depth within 0.27% of the single-precision result on
average. The CPU providers hide the problem: ONNX Runtime's CPU provider casts
operators without half-precision kernels back to single precision, and
OpenVINO's CPU device computes in single precision anyway.

Which nodes need single precision depends on the model, so `dp2` cannot ship a
fixed list. The accuracy of a half-precision variant also depends on the
backend. From the same file, MIGraphX gives depth within 0.27% of the
single-precision result on average, and ONNX Runtime's WebGPU provider 0.5.0
within 2.8%, with 22% at worst. A variant therefore has to be checked on the
backend that will run it.

The `dp2-graph` crate already converts a model to half precision with chosen
operators or nodes kept in single precision, and exposes intermediate tensors so
a runtime can report their range.

## Decision

### What a variant is

A variant is a file that `dp2` derives from a downloaded model for one kind of
backend. The first kind is a half-precision copy with calibrated
single-precision nodes. A variant records:

- the model and the revision that it comes from, by the source file's SHA-256;
- the kind of variant and its parameters, such as the single-precision nodes;
- the version of the conversion and validation, so a change to either
  invalidates old results;
- the result of its validation on each backend where it was checked.

A streaming model's variant also passes its temporal state between frames in
half precision. The graph returns that state as `present_*` outputs and reads it
again as `past_*` inputs, so a cast to single precision at the output and back
at the input would cost time on every frame and change nothing. Every other
input and output stays single precision.

### Calibration

Calibration finds the tensors whose values come close to half precision's limit.
The inference process (see [inference-process.md](inference-process.md)) runs
the single-precision model on the CPU over a few frames, with every intermediate
tensor exposed, and records each tensor's largest magnitude. The frames come
from the current input, so calibration needs no bundled images, and nothing
leaves the machine.

A tensor is at risk when its largest magnitude exceeds a sixteenth of 65504,
which leaves room for inputs brighter or more varied than the calibration
frames. Every node that writes an at-risk tensor stays single precision, and so
does every node that reads one, because the reader would otherwise receive the
value already rounded or overflowed. The tensor itself passes between them in
single precision. For Depth Pro 2 Small this selects the first block's `MatMul`
and `Softmax`.

When a `Softmax` stays single precision, so does each `MatMul` that reads its
output, which is the product of the attention weights and the values. MIGraphX
2.19 compiles the two `MatMul`s and the `Softmax` of an attention block as one
kernel. With a cast between the `Softmax` and the second `MatMul`, it fails to
compile the model ("'tosa.reduce_max' op can't trace the reduction output to a
kernel result"). Depth Pro 2 Small therefore keeps three nodes of its first
block in single precision.

### Tensors that the backend protects itself

Some backends compute part of a half-precision graph in a wider type. MIGraphX
2.19 computes the attention kernels in single precision unless
`MIGRAPHX_DISABLE_FP32_SOFTMAX` is set, so it returns correct depth for a copy
of Depth Pro 2 Small with every node in half precision. With that variable set,
the same copy returns NaN for every pixel. On such a backend the
single-precision nodes around the first block's scores only add casts, and they
keep MIGraphX from compiling the block as one kernel. On a Radeon 860M the
streaming Small model takes 40 ms per frame with every node in half precision
and 48 ms with the three single-precision nodes, at the same accuracy (0.32%
mean relative difference from the CPU in both cases).

Calibration therefore gives two lists of single-precision nodes. The second is
the list above. The first leaves out the tensors whose magnitude exceeded 65504
during calibration. Such a tensor overflows in every half-precision computation
of the calibration frames, so a backend that still returns the reference depth
for those frames computes the tensor in a wider type itself. A tensor between a
sixteenth of 65504 and 65504 stays on the first list: it fits in half precision
for the calibration frames, so they cannot show what the backend does when
another input makes it overflow.

The variant worker checks the candidate from the first list first, when the
lists differ, and uses it if it passes validation on the backend. Otherwise it
continues with the second list. A backend that computes everything in half
precision fails the first candidate with non-finite depth, which costs one
conversion and one model load.

### Measuring operators on the backend

If the calibrated variant fails the depth comparison, the variant worker exposes
activations from the original model on the CPU. It feeds them to independent
half-precision operators on the target backend. Each operator receives the CPU
reference inputs, so an error in one operator cannot change the inputs of
another. The worker measures batches of operators to limit the memory for
exposed tensors.

For each output tensor, the worker divides the largest absolute error by the
largest magnitude in the reference tensor. This detects localised errors without
dividing by individual values close to zero. The worker takes the largest result
across the calibration frames and the node's outputs. Each retry adds nodes
above a lower threshold. The first threshold is 0.4%, about eight times the
maximum relative error from rounding a normal value once to half precision. The
threshold halves at each retry down to 0.05%. The end-to-end depth comparison
decides whether the converted model is accurate enough.

### Validation

Before a backend uses a variant, the inference process runs it on that backend
over the calibration frames and compares the depth with the single-precision
result on the CPU. The variant passes if no pixel is infinite or NaN and the
mean relative difference stays below 1%. The inference process also runs both
models on the same backend. Each model runs the same sequence of frames twice to
warm up, then nine more times to measure inference. The variant's median time
per frame must be at least 10% lower than the original's. The margin allows for
ordinary timing variation and requires a worthwhile speed gain.

When the final accuracy check or the speed check fails, the cache records the
reason and the backend keeps using the original model. The result applies to the
source digest, conversion and validation version, provider, and versions of ONNX
Runtime, the plugin and the driver. A change to any of those requires a new
check.

### Released graphs

The Nix module can install a released mixed-precision Small Streaming graph with
`services.dp2.executionProviders.migraphx.releasedModels`. The graph is for
research use under the Apple Machine Learning Research Model License Agreement.
The package includes the licence and attribution. The module enables the graph
for gfx1152 with ONNX Runtime 1.27.1 and the MIGraphX 1.0.0 plugin for ROCm
10.2.0.

The inference worker uses the released graph for the pinned built-in model when
the fitted grid is 22×40 patches. It uses the original graph for other grids and
if it cannot load or run the variant. MIGraphX compiles either graph locally and
caches the compiled program for subsequent sessions.

### When variants are made

With `dp2 run --model-variants prepare`, the model manager makes a local variant
when a backend that benefits from half precision first loads the model. The
backend runs the single-precision model until the variant passes its checks.
Clients can follow and cancel the conversion job.

Conversion and calibration run in the inference process, which already maps the
model and has a CPU session. The model file then never passes through the
daemon, and a crash during conversion has the same consequences as a crash
during inference.

### Storage

Variants live in the model cache, next to the files that they come from, and the
cache's manifest lists them. Each backend has its own file and record of the
nodes in single precision. Removing a model removes its variants. A refresh that
brings a new revision removes the variants of the old one, because their source
digest no longer matches. Partial files follow the cache's existing rules, and
the manifest records a variant only once its file is complete.

Compiled programs, such as MIGraphX's, stay in the separate compiled-model
directory. Their providers key them by the model's contents, so a new variant
gets a new compiled program without `dp2` tracking it.

### Which backends use which variant

Each backend declares the kinds of variant that it can use. MIGraphX, CUDA and
WebGPU can use the half-precision variant. The CPU providers and OpenVINO's CPU
device use the single-precision model, because they gain nothing from it. A
backend that is not in the list uses the single-precision model.

## Consequences

- On machines where a GPU backend validates the half-precision variant, depth
  runs several times faster after a one-off conversion.
- A failed accuracy or speed check costs one attempt for each model and software
  combination. The backend keeps using the original model.
- The model cache gains derived files, which removal, refreshes and the manifest
  must cover.
- The inference process gains conversion, calibration and validation, which use
  `dp2-graph` and its CPU session.

## Testing

- Unit tests cover the choice of single-precision nodes from recorded ranges,
  the validation thresholds, the manifest's records and invalidation, all with
  fakes.
- `dp2-graph`'s tests cover the conversion itself.
- An integration test calibrates and converts a small generated model with an
  operator whose output exceeds half precision, and checks that the operator
  stays single precision.
- bonington covers MIGraphX and WebGPU with Depth Pro 2.

## Unverified

- Whether the calibration margin of sixteen is enough for every input that a
  camera can produce, or too cautious for other models.
- Whether CUDA or WebGPU compute the first block's scores in a wider type. The
  first candidate decides it on each machine.
- How the larger Depth Pro 2 models behave in half precision.
- Whether every runtime keeps the casts around single-precision nodes. MIGraphX
  removes a cast to half precision that is followed by a cast back, so a variant
  must not depend on such a pair. `dp2-graph` no longer produces one.
