# Deformable DETR reading note

- Deformable DETR replaces dense attention over all image tokens with sparse
  sampling around a reference point.
- Each query attends to a fixed number of points at several feature levels.
- The relevant controls are the number of levels `L` and points per level `P`.
- Sampling points are predicted per query and attention head.
- Multi-scale features preserve coarse semantics and fine spatial detail.
- The sparse design reduces the dependence on the total flattened token count.
- Encoder queries are flattened feature tokens; decoder queries are object
  queries.
- The paper reports faster convergence and better small-object behavior than
  dense DETR.
- The paper's equations define learned offsets and attention weights around
  reference points.
- This project will use `grid_sample` as a pure-PyTorch implementation.
- Coordinate normalization and `align_corners` are implementation assumptions.
- FLOPs from the profiler are counted operator-wise, not assumed complete.
