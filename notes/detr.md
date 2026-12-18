# DETR reading note

- DETR formulates detection as a set prediction problem.
- A fixed set of learned object queries is decoded into object predictions.
- Each query predicts a class and a bounding box, including a no-object class.
- Bipartite Hungarian matching assigns predictions to ground-truth objects.
- The matching cost combines classification, box L1, and generalized IoU terms.
- The set loss is computed after matching, which removes duplicate detections
  without a conventional NMS stage.
- Deformable DETR keeps the set-prediction and matching formulation.
- Its main change is sparse multi-scale feature sampling in attention.
- The number of object queries affects decoder work but is not the same as the
  number of sampled points in deformable attention.
- This project treats the matching description as paper background.
- Any latency or FLOP value reported here must come from the local profiler.
