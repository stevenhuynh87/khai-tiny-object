"""Run a small profiler sanity check and write one CSV result."""

from __future__ import annotations

import csv
import os
import platform
import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 2025
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.profile import profile_model  # noqa: E402


class SanityModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def main() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    model = SanityModel()
    input_shape = (1, 3, 64, 64)
    result = profile_model(model, input_shape)
    output_path = PROJECT_ROOT / "results" / "profile_sanity.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "model": "SanityModel",
        "seed": SEED,
        "device": result.device,
        "gpu_name": (
            torch.cuda.get_device_name(0) if result.device.startswith("cuda") else "cpu"
        ),
        "gpu_vram_bytes": (
            torch.cuda.get_device_properties(0).total_memory
            if result.device.startswith("cuda")
            else ""
        ),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda or "",
        "precision": result.precision,
        "input_shape": "x".join(str(value) for value in result.input_shape),
        "parameter_count": result.parameter_count,
        "counted_flops": result.flop_report.counted_flops,
        "flops_complete": result.flop_report.is_complete,
        "zero_flop_operators": "|".join(result.flop_report.zero_flop_operators),
        "unsupported_operators": "|".join(result.flop_report.unsupported_operators),
        "latency_ms": f"{result.latency_ms:.6f}",
        "peak_memory_bytes": result.peak_memory_bytes or "",
        "peak_memory_metric": "peak_allocated_including_model_and_input",
        "warmup_iterations": result.warmup_iterations,
        "measured_iterations": result.measured_iterations,
    }
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(f"Profile sanity result saved to {output_path}")
    print(row)


if __name__ == "__main__":
    main()
