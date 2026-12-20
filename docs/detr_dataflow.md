# Deformable DETR dataflow

This note separates shapes and costs stated by Deformable DETR from choices that
are implementation assumptions for this project. Let `B` be batch size, `C` the
model width, `H` the number of attention heads, `L` the number of feature levels,
`P` the sampling points per head and level, and `D = C / H`.

## Multi-scale feature flow

1. An image enters the backbone and produces level `l` with shape
   `B x C x H_l x W_l`, typically at progressively lower spatial resolutions.
2. Each level is flattened to `B x (H_l W_l) x C`; all levels are concatenated
   into `B x N x C`, where `N = sum_l(H_l W_l)`.
3. `spatial_shapes` stores `(H_l, W_l)` for each level and
   `level_start_index` stores the prefix offset of each level in the flattened
   sequence.
4. Encoder self-attention uses every flattened token as a query. Decoder
   cross-attention uses `N_q` object queries and returns `B x N_q x C`.
5. For each query, head, level, and point, the module predicts a 2-D sampling
   offset and an attention weight. The sampled values are combined across
   `L x P` points and projected back to `C` channels.

## Cost model

The deformable aggregation samples `N_q x H x L x P` locations. With channel
width `C` and per-head width `D`, the value aggregation work is approximately
`O(B x N_q x H x L x P x D)`, which is `O(B x N_q x L x P x C)`.
Offset and weight projections add terms proportional to `B x N_q x C x H x L
x P` under the usual linear projections. This avoids the dense attention term
`O(B x N_q x N x C)` when `N` is large.

The paper defines the multi-scale sampling mechanism and its sparse complexity;
exact FLOP totals depend on projection layers, tensor layouts, and the selected
feature resolutions. The equations above are a cost model, not a measured
benchmark.

## Pure-PyTorch implementation assumption

This project will represent each level as `B x C x H_l x W_l`, reshape predicted
sampling coordinates to a grid, normalize coordinates to `[-1, 1]`, and call
`torch.nn.functional.grid_sample` for bilinear interpolation. This is an
implementation choice, not a claim that the paper mandates `grid_sample`.
`align_corners`, padding behavior, coordinate order, and masking of invalid
locations must be recorded with any benchmark because they affect numerical
results and latency.
