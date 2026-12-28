# Sprint 04 compute budget

**Provisional configuration • 26 December 2026 • [Issue 4](https://github.com/stevenhuynh87/khai-tiny-object/issues/4)**

## Constraints from PLAN v2, §9

- One GPU, 12 GPU-hours maximum per run, 25–30 runs across the research plan. This implies 300–360 GPU-hours only if every run reaches the cap. The sprint's 12 hours of human work are separate.
- Start with a small pretrained backbone, 640 px, AMP, microbatch one and gradient accumulation. Prefer ResNet-18. Consider ResNet-50 when memory permits. PLAN assumes 12 GB. This machine has 8 GiB.
- If the total exceeds capacity, cut extra seeds first, then the AI-TOD-v2 ReDHF run, then the number of k values. Protect the measurements needed to estimate seed variation at G1.
- Sprint 05 measures a full run and updates the forecast in `docs/compute_actuals.md`. Issue 07 freezes the budget. A one-epoch subset cannot determine the complete schedule.

## Tested configuration

| Item | Value |
|---|---|
| Platform | Windows, RTX 3060 Ti 8 GiB, driver 610.88, PyTorch 2.5.1+cu121, CUDA runtime 12.1 |
| Backbone | timm resnet50.a1_in1k with 265/265 verified state entries. Local cache available. ResNet-18 unavailable offline. |
| Detector | Transformers 4.57.6 Deformable DETR, 3+3 layers, 128 channels, FFN 512, four scales, 8 heads, 4 points, 320 queries, 10 foreground logits |
| Data | VisDrone2019-DET COCO, Python Random(2025) sampled independently per split over sorted IDs, no replacement, ceil(N / 20). Preserve the sampled order. |
| Input | Longest side capped at 640, half-up rounding, no upsampling, crop, padding or augmentation. 168 train frames at 480 × 640 and 156 at 360 × 640 (H × W). |
| Optimizer | AdamW, detector LR 2e-4, backbone LR 2e-5, weight decay 1e-4, grad norm clip 0.1. FP16 autocast for forward, FP32 matching/loss, initial scaler 1024. |
| Steps | One epoch, 324 microbatches of 1, accumulate 4, 81 optimizer updates. Seed 2025. No claim of bitwise deterministic GPU execution. |
| Evaluation | 28 images for diagnostic validation loss and top prediction inspection. No official AP, APs or APt. No checkpoint selection. |

There are 305 positives in the densest sampled image. The usual 300 queries cannot cover every foreground object there. We used 320 for this subset. Across all training images, nine have more than 320 positives and the maximum is 902. Review query capacity before a full run. Do not discard dense images to accommodate this setting.

## Measurements

Evidence directory: [smoke_640_seed2025_r3](../results/sprint04/smoke_640_seed2025_r3/). The measurements below are from a fresh run in the project's Python 3.12.10 environment on 26 December. The earlier diagnostic runs remain separate.

| Phase | Images | Seconds | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|
| Train | 324 | 40.14 | 1,106.08 MiB | 1,190.00 MiB |
| Validation | 28 | 1.50 | 338.69 MiB | 1,190.00 MiB |

- The measured pipeline took 49.61 s including profiling, excluding import/startup. No OOM, no skipped optimizer updates. CUDA allocator figures cover this PyTorch process. Reserved memory can persist from training into evaluation.
- The first/last 50 mean losses fell from 16.5496 to 5.8930. The decrease was 64.39%. Step 2 reached 224.58 on an image with two positives. Median loss fell from 11.6492 to 5.9363. Mean validation loss was 5.6794.
- To check the influence of step 2, the means of four consecutive 81-image segments were 14.24, 8.91, 6.57, 5.93. All 324 observations are retained. Validation measures diagnostic loss and one detection per image, without AP evaluation.
- After eval, the first validation image (ID 85, 1 × 3 × 360 × 640) was profiled with AMP FP16, 50 warmups, 200 synchronized timed forwards. Mean forward time was 25.044 ms. This excludes I/O, preprocessing, matching and postprocessing.
- 27,879,632 parameters including frozen tensors. PyTorch counted 46,748,958,720 FLOPs for convolution, addmm and bmm. The CSV flags 45 uncounted operator types including grid sampling, normalization and softmax. Avoid comparison to full theoretical counts.
- Before launching another run, check GPU occupancy and the remaining time budget. Stop on OOM, invalid loss or timeout. Use a distinct run ID for any retry. Only if memory fails should 512 px be tested and reported as a deviation. No fallback was needed.

## Reproduce from this worktree

Run these commands from the repository root on a machine with a CUDA GPU and the project sibling folder. Adjust the Python and data locations on a different machine. The [run config](../results/sprint04/smoke_640_seed2025_r3/config.json) records package versions, model config, COCO hashes and the checkpoint SHA-256. The observed TensorBoard version is 2.21.0 while the repository pins 2.18.0. No packages were upgraded. SciPy 1.17.1, used for Hungarian matching, is now explicit in requirements.txt. The existing local environment passed pip check. A clean install with the pinned TensorBoard version remains untested.

```powershell
$py = '..\khai-tiny-object\.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $py -m pytest -q tests/test_sprint04_evidence.py
& $py -m pytest -q tests
& $py -m scripts.smoke_sprint04 --data-root '../khai-tiny-object/data/VisDrone2019-DET' --run-id smoke_640_new
```

If the pinned HF cache is unavailable, pass `--weights` pointing to [model.safetensors](https://huggingface.co/timm/resnet50.a1_in1k/tree/767268603ca0cb0bfe326fa87277f19c419566ef). The script refuses unexpected hashes or an existing output directory. The local run used the existing venv directly. The source hashes in config.json refer to the exact on-disk bytes at runtime, including Windows line endings.

Running the script directly from VS Code is also supported. With no arguments it shows help and exits without allocating a training run. Supply an explicit dataset root. Run names are generated from the time when omitted. If a name is already taken, choose another one. For example, from the parent workspace:

```powershell
& .\khai-tiny-object\.venv\Scripts\python.exe .\khai-tiny-object-git\scripts\smoke_sprint04.py --data-root .\khai-tiny-object\data\VisDrone2019-DET --run-id smoke_direct_new
```

## Files written per run

- `config.json` records reproducibility metadata. `train.csv` and `eval.csv` include ordered image IDs, target counts and losses. Eval boxes use original pixel coordinates.
- `train.json`, `eval.json`, `profile.csv` and `summary.json` provide measurements. TensorBoard stores the two loss series locally. A failed run keeps the partial trace and `failure.json`.
- Keep datasets, pretrained weights, TensorBoard events, terminal logs and failed attempts local. Share only reviewed code, documentation and compact, path-free evidence.
