# Sprint 01 Report

## Evidence

- Repository: `stevenhuynh87/khai-tiny-object`
- Branch: `issue-01-environment-redhf`
- Check date: 2026-12-10
- Python: 3.12.10
- PyTorch: 2.5.1+cu121
- Torchvision: 0.20.1+cu121
- CUDA runtime: 12.1
- GPU: NVIDIA GeForce RTX 3060 Ti
- VRAM: 8.00 GiB
- FP16 CUDA matrix multiplication: 2048 x 2048 completed successfully
- Environment check: PASS

## Validation

The check was run with the existing environment at
`F:\Jetson_CVPR\Jetson_Tiny_Object\khai-tiny-object\.venv\Scripts\python.exe`:

```powershell
& "F:\Jetson_CVPR\Jetson_Tiny_Object\khai-tiny-object\.venv\Scripts\python.exe" `
  scripts\env_check.py
```

The script verifies CUDA availability, reports the GPU and VRAM, executes an
FP16 matrix multiplication, synchronizes CUDA, and rejects non-finite output.

## ReDHF Pass 1

- The paper identifies weak fine-grained details and dense background noise as
  the main barriers to reusing the discarded highest-resolution feature.
- CSDF semantically enhances the highest-resolution feature and injects details
  into the shallow feature at moderate cost.
- EGSS supplies training-time ellipse-guided classification and localization
  supervision and is removed during inference.
- FSQI exposes multi-scale features to decoder queries so they can aggregate
  pixel-level details and higher-level semantics.
- Reported gains are +1.4 AP on AI-TOD-v2, +1.6 AP on VisDrone, and +1.5 AP on
  SODA-D; the paper also reports notable gains on tiny and small objects.
- The paper reports 35.7% AP on AI-TOD-v2 and 20.8% APvt, 40.6% AP on
  VisDrone, and 38.7% AP on SODA-D.
- The reported DINO-4scale ReDHF variant reduces GFLOPs by 86.7% relative to
  directly integrating the highest-resolution feature.
- These values are paper-reported evidence, not independently reproduced
  measurements.

## Status and Gaps

- The environment check passes on the available 8 GiB GPU.
- The 12 GiB GPU target stated in Issue #1 was not available for validation.
- The repository contains the paper PDF but no implementation or benchmark
  results yet.
- TensorRT, Jetson, robustness, and matched-control benchmark evidence remain
  pending.
- No claim of accuracy or latency improvement is made until independent
  evaluation across seeds 2025, 2026, and 2027.
