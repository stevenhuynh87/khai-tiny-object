#!/usr/bin/env python3
"""Validate the Python, PyTorch, CUDA, and FP16 execution environment."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("PYTHONUTF8", "1")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import torch
import torchvision

MATMUL_SIZE = 2048


def format_gib(byte_count: int) -> str:
    return f"{byte_count / (1024 ** 3):.2f} GiB"


def run_fp16_matmul() -> float:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    left = torch.randn((MATMUL_SIZE, MATMUL_SIZE), dtype=torch.float16, device=device)
    right = torch.randn((MATMUL_SIZE, MATMUL_SIZE), dtype=torch.float16, device=device)

    torch.cuda.synchronize(device)
    started_at = time.perf_counter()
    result = torch.matmul(left, right)
    torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - started_at

    if result.shape != (MATMUL_SIZE, MATMUL_SIZE):
        raise RuntimeError(f"Unexpected result shape: {tuple(result.shape)}")
    if not torch.isfinite(result).all().item():
        raise RuntimeError("FP16 matrix multiplication produced non-finite values.")

    return elapsed_seconds


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"CUDA runtime: {torch.version.cuda or 'N/A'}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is required for this environment check.", file=sys.stderr)
        return 1

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"VRAM: {format_gib(properties.total_memory)}")

    try:
        elapsed_seconds = run_fp16_matmul()
    except Exception as error:
        print(
            f"ERROR: FP16 CUDA matrix multiplication failed: {error}",
            file=sys.stderr,
        )
        return 1

    print(
        "FP16 CUDA matmul: "
        f"{MATMUL_SIZE}x{MATMUL_SIZE} completed in {elapsed_seconds:.3f} seconds"
    )
    print("Environment check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
