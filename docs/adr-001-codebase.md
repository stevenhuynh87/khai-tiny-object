# ADR-001: Pure-PyTorch DETR codebase for Sprint 04

- Status: **proposed; awaiting supervisor review**
- Date: 2026-12-13
- Issue: #4

## Goal and constraints

Build a small end-to-end VisDrone train/eval smoke test with no locally compiled CUDA operators. The plan assumes a 12 GB GPU, but the available RTX 3060 Ti has **8 GiB VRAM**. The smoke test must be measured on 8 GiB before any feasibility claim.

Selection criteria: public source and compatible license; a demonstrable pure-PyTorch deformable-attention path; reproducible PyTorch training/inference; simple integration with the Sprint 03 COCO conversion; reasonable memory use at 640 px. Do not equate a published GPU benchmark with an 8 GiB feasibility test.

## Candidates

| Candidate | Source / license | Pure PyTorch feasibility | Decision |
|---|---|---|---|
| Hugging Face Deformable DETR | Transformers (Apache-2.0); pinned dependency transformers==4.57.6 | The configuration exposes disable_custom_kernels=True; must verify train/backward on the local environment | **Engineering smoke-test candidate** |
| Dome-DETR-S | Official RicePasteM/Dome-DETR (Apache-2.0); official VisDrone checkpoint exists | Pure-PyTorch path for the full model and 8 GiB fit are **not yet verified**. Official VisDrone training configuration lists 4 x RTX 4090 | **Research anchor to reproduce separately** |
| RT-DETR | Transformer implementation with a disable_custom_kernels option in its configuration | Could be a fallback, but exact 8 GiB training footprint and chosen implementation must be verified | Reserve |
| Original Deformable-DETR implementation | Public code with reference PyTorch sampling core | Official workflow historically uses compiled MSDeformAttn; manual replacement and train/backward equivalence need verification | Reserve |

## Provisional decision

1. Use Hugging Face **DeformableDetrForObjectDetection** with the project-pinned Transformers version as a minimal engineering baseline, setting disable_custom_kernels=True explicitly. This is NOT claimed to reproduce Dome-DETR or ReDHF.
2. Keep **Dome-DETR-S** as the target research baseline. Inspect its actual attention implementations, training recipe, and model dependencies before considering a verified pure-PyTorch port. Do not replace the research anchor silently.
3. For the first smoke test, use VisDrone2019-DET, image maximum side 640 px, batch=1, gradient accumulation=4, AMP on CUDA, seed 2025, and 5% of train (324 images) with a small validation subset (28 images). Reduce image size to 512 if needed and record the deviation.
4. Model-facing labels are contiguous 0..9; COCO source IDs remain 1..10. Ignore regions are not foreground targets. The official VisDrone-compatible evaluator is not implemented in Sprint 04; do not report diagnostic COCO AP as official AP.
5. Record peak CUDA memory, loss trace, params, counted FLOPs (with unsupported operators listed), inference latency, model revision and training configuration. One epoch is a feasibility smoke test, not an accuracy experiment.

## Acceptance gates

- Confirm source/code licensing and the exact third-party dependency versions.
- Confirm that attention forward and backward work with disable_custom_kernels=True **without building CUDA extensions**.
- Complete a 5%/one-epoch smoke run with finite loss and no out-of-memory failure on the actual 8 GiB GPU.
- Inspect the loss trajectory; do not claim loss decreases until measured.
- Write profile CSV after eval and mark incomplete FLOP coverage explicitly.
- Obtain supervisor agreement on the final codebase before treating this ADR as accepted.

## References

- HF Deformable DETR model and kernel config: https://huggingface.co/docs/transformers/v4.53.0/model_doc/deformable_detr
- Official Dome-DETR implementation and VisDrone configs: https://github.com/RicePasteM/Dome-DETR
- Original Deformable-DETR: https://github.com/fundamentalvision/Deformable-DETR
- RT-DETR configuration: https://github.com/huggingface/transformers/blob/main/src/transformers/models/rt_detr/configuration_rt_detr.py
