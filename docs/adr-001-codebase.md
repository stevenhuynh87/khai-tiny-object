# ADR-001: Pure-PyTorch DETR codebase for Sprint 04

- **Proposed, awaiting supervisor review.** The engineering smoke test passed locally.
- Proposed 2026-12-13. Rechecked in the project environment on 2026-12-26.
- [Issue #4](https://github.com/stevenhuynh87/khai-tiny-object/issues/4)

## Goal and constraints

Build a small end-to-end VisDrone train/eval smoke test with no locally compiled CUDA operators. PLAN v2 assumes 12 GB. The test below used the available 8 GiB RTX 3060 Ti.

Selection criteria: public source and compatible license; a demonstrable pure-PyTorch deformable-attention path; reproducible PyTorch training/inference; simple integration with the Sprint 03 COCO conversion; reasonable memory use at 640 px. Do not equate a published GPU benchmark with an 8 GiB feasibility test.

## Candidates

| Candidate | Source / license | Pure PyTorch feasibility | Decision |
|---|---|---|---|
| HF Deformable DETR | Public Transformers 4.57.6, Apache-2.0 | PyTorch grid sampling observed in CUDA train/backward tests and detector profiling. The reduced configuration completed train/eval on 8 GiB. | **Engineering candidate** |
| Dome-DETR-S | Public RicePasteM/Dome-DETR, Apache-2.0 | Local Dome-S-VisDrone.yml disables the optional deformable encoder. The decoder calls deformable_attention_core_func_v2 with a grid_sample path. The separate ops directory contains a CUDA extension. End-to-end training and 8 GiB fit remain unverified. | **Research anchor retained** |
| RT-DETR | Public HF Transformers 4.57.6, Apache-2.0 | modeling_rt_detr.py has a grid_sample implementation. No local backward or memory result for this candidate. | Reserve |
| Original Deformable-DETR | Public fundamentalvision/Deformable-DETR, Apache-2.0 | The reference ms_deform_attn_core_pytorch exists alongside the compiled operator. Selecting it requires reviewing imports and verifying backward. No local fit claim. | Reserve |

## Provisional decision

1. Propose HF DeformableDetrForObjectDetection for the engineering test. Retain Dome-DETR-S as the research anchor. This run establishes feasibility only. The research baseline still requires a decision.
2. Use a pretrained timm ResNet-50 because its verified weights were available offline. ResNet-18 was preferred but uncached. Reduce the transformer to 3 encoder and 3 decoder layers, width 128, FFN 512, four scales. Keep one-stage mode and 320 fixed queries. See [compute budget](compute_budget.md).
3. In this Transformers version the attention class is decorated for optional Hub kernels. Set `disable_custom_kernels=True`, require the optional kernels package to be absent, and check dispatched operators. The flag alone is insufficient evidence. CUDA here means standard PyTorch GPU execution.
4. The initial timm pretrained constructor retained only 212/265 matching backbone state entries after detector initialization. Build the detector first, then strictly load the 265 required tensors from the SHA-256-pinned safetensors file. All 265 matched exactly before optimization. The recorded constructor flag `use_pretrained_backbone=false` prevents automatic loading.
5. License scope covers the public implementations. Keep source notices if redistributing code. Dataset and weight redistribution require separate checks. Neither is included here.

## Model boundary proposed for review

Retain official IDs 1–10 in the stored COCO files. The 10-column classifier uses sigmoid focal loss. The Hungarian matcher indexes those columns directly. Map foreground IDs to 0–9 at the interface and add one on output. ID 10 (motor) uses column 9. The criterion builds an extra unmatched entry and discards it before focal loss. No eleventh foreground logit is needed. Tests check both directions, invalid IDs, empty targets and the gradient sign at the motor logit.

The Sprint 03 loader supplies absolute XYXY boxes and pixels in [0,1]. Resize once with the rounded longest-edge rule, convert boxes to normalized CXCYWH, and normalize image channels using ImageNet statistics. Batch one needs no padding. Decode to original pixels. Keep ignored boxes separate. The smoke evaluation records loss and a top prediction per image. Official ignore handling and APt remain pending for Sprint 05.

## Evidence and remaining gates

- **Passed locally** on 26 December 2026. The [run summary](../results/sprint04/smoke_640_seed2025_r3/summary.json) records 324 training images, 81 updates, 28 validation images and no OOM. The first and last 50 mean losses were 16.5496 and 5.8930. The first window contains a large outlier. Corresponding medians were 11.6492 and 5.9363.
- **Partial FLOP coverage**. The [profile](../results/sprint04/smoke_640_seed2025_r3/profile.csv) lists unsupported operators, including grid sampling. The profiler temporarily disables parameter gradients during counting and restores each flag even if counting fails. This avoids a PyTorch 2.5 ModuleTracker assertion on views of the query embeddings while preserving shared parameters.
- **Tests**. [Interface tests](../tests/test_sprint04.py) verify the sign of each class gradient, two-way label conversion, resize geometry and CPU/CUDA sampling gradients. [Evidence tests](../tests/test_sprint04_evidence.py) recompute loss windows and reconcile the CSVs with the summary without access to the dataset.
- **Pending**. Supervisor approval of the codebase and mapping, review of the eventual PR into main, merge and issue closure. The current work is local.

## References

- Source licenses checked for [Transformers](https://github.com/huggingface/transformers/blob/v4.57.6/LICENSE), [Dome-DETR](https://github.com/RicePasteM/Dome-DETR/blob/master/LICENSE) and [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR/blob/main/LICENSE).
- [Transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/) and [attention](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/deformable_detr/modeling_deformable_detr.py)
- [Matcher and loss](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/loss/loss_deformable_detr.py)
- [Pinned backbone](https://huggingface.co/timm/resnet50.a1_in1k/tree/767268603ca0cb0bfe326fa87277f19c419566ef)
- Official Dome-DETR implementation and VisDrone configs: https://github.com/RicePasteM/Dome-DETR
- Original Deformable-DETR: https://github.com/fundamentalvision/Deformable-DETR
- [RT-DETR attention](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/rt_detr/modeling_rt_detr.py)
