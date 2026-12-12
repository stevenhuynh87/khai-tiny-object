# Tooling

- TensorBoard is the logging and visualization tool for experiment results.
- Ruff and Black provide linting and formatting.
- Pre-commit runs both tools before commits.
- The supported runtime is Python 3.12 with PyTorch 2.5.1 and torchvision 0.20.1
  built for CUDA 12.1.
- The environment check is `scripts/env_check.py`; it requires CUDA and verifies
  a synchronized FP16 matrix multiplication.
- Branches use `issue-XX-short-description`.
- Experiment outputs belong in `results/`; project decisions belong in `docs/`.

## Validation

```powershell
python scripts\env_check.py
pre-commit run --all-files
```
