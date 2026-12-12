# Khai Tiny Object

Research workspace for tiny-object detection on edge devices.

## Repository layout

- `configs/`: experiment configuration files.
- `src/`: reusable dataset, model, training, evaluation, and deployment code.
- `scripts/`: setup and validation entry points.
- `docs/`: project decisions and sprint reports.
- `results/`: experiment outputs and benchmark evidence.
- `paper/`: paper-related artifacts.
- `notes/`: reading notes and open questions.

## Environment setup

Use Python 3.12 and a CUDA-enabled PyTorch installation:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pre-commit
pre-commit install
```

Validate the environment:

```powershell
python scripts\env_check.py
```

The check requires CUDA, reports the active GPU and VRAM, and runs a synchronized
FP16 matrix multiplication.

## Development conventions

- Use branch names in the format `issue-XX-short-description`.
- Keep experiment outputs in `results/`.
- Record architectural and workflow decisions in `docs/`.
- Run `pre-commit run --all-files` before opening a pull request.
- Use TensorBoard for experiment logging.
