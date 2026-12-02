<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Int8 model variants

Status: proposed. This note extends [model-variants.md](model-variants.md).

## Context

With MIGraphX, Depth Pro 2 Small's fp16 variant takes about 48 ms on bonington's
Radeon 860M: about 20 depth maps per second against the camera's 30 frames. The
RDNA 3 and 3.5 matrix instructions run int8 operands at twice the rate of fp16,
so an int8 variant could reach the 33 ms that 30 frames per second needs, if it
stays accurate.

An earlier attempt quantised every weight to 8 bits through
`com.microsoft.MatMulNBits` and gave 4.12 % mean depth error, above the 1 %
limit of `VariantCheck`. It quantised only weights, with no calibration and no
layer left at higher precision. The matrix instructions also need int8
activations, which that attempt did not have.

## Proposal

Add `VariantKind::Int8`, made and checked by the variant job like the fp16
variants and offered for MIGraphX first.

### Quantisation

- Weights: symmetric int8 with a scale per output channel, so channels with
  small weights keep their precision.
- Activations: symmetric int8 with one scale per tensor, chosen from
  calibration. The scale covers the 99.99th percentile of each tensor's
  magnitude across the calibration frames, so rare outliers clip and do not
  widen the scale for every other value.
- Form: dp2-graph inserts ONNX `QuantizeLinear` and `DequantizeLinear` pairs
  around each quantised operator's inputs. ONNX Runtime's MIGraphX provider
  accepts these operators, and MIGraphX fuses each pair with the operator into
  an int8 kernel. The graph stays a standard ONNX model and runs, more slowly,
  on any provider, so the CPU can check it.

### Which layers

- Start from the operators that dominate the time: the MatMul and Gemm of the
  projections and the MLP layers, and the convolutions of the decoder.
- Measure each candidate layer's error as the fp16 variants do: feed it the CPU
  reference activations, quantised, and compare its output with the fp32 output.
  Keep a layer in fp16 when its relative peak error exceeds a threshold, halving
  the threshold up to three times until the whole variant passes.
- Attention scores, Softmax, LayerNorm and GELU stay in fp16. Block 0's
  attention logits reach 2.18 million, which does not fit in fp16 either, so the
  existing fp32 nodes stay as they are.

### Calibration

The fp16 variants calibrate on the latest input frame. Int8 scales need a
spread: the variant job collects 32 frames from the input, at least a second
apart, before it starts. With fewer than 32 frames available, the job waits and
reports progress.

### Checks

- Accuracy: `VariantCheck` against the fp32 model on the CPU, the same 1 % mean
  relative difference limit as the other variants.
- Speed: at least 10 % faster than the best variant already installed for the
  provider, not only faster than fp32, so an int8 variant replaces the fp16 one
  only when it is faster.
- The cache keys the variant by model, provider, environment and calibration
  version, as for fp16.

## First measurement

Before building the selection, measure the ceiling. ONNX Runtime's MIGraphX
provider has its own int8 mode (`migraphx_int8_enable` with a calibration
table), which quantises the whole program. If AMD's plugin accepts it, timing
Depth Pro 2 Small with it on bonington shows how fast full int8 is on gfx1152
and whether MIGraphX uses the int8 matrix instructions there. If full int8 is
not clearly faster than fp16, selective int8 cannot be either, and the variant
kind is not worth building.

## Testing

- dp2-graph: the QDQ rewrite of a small graph computes the same result as fake
  quantisation in plain Rust, per channel and per tensor, and leaves the kept
  operators untouched.
- The variant job: a fake maker returns an int8 outcome, and the manager
  installs it only when it beats the installed fp16 variant.
- The inference-child check makes an int8 variant on the CPU provider, which
  runs QDQ graphs, and checks its accuracy. Speed on MIGraphX needs bonington.

## Alternatives

- The provider's whole-program int8 mode gives no control over which layers stay
  at higher precision, and it ties the variant to one provider.
- 4-bit weights through `MatMulNBits` halve memory traffic again but leave the
  activations in fp16, so the matrix instructions do not apply.
- A smaller model: see
  [motion-compensated-depth.md](motion-compensated-depth.md) for why the project
  keeps Depth Pro 2.
