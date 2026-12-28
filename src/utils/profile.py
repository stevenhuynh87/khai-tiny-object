"""Measure model parameters, counted FLOPs, latency, and peak device memory."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode


@dataclass(frozen=True)
class FlopReport:
    """Counted FLOPs, structural zero-FLOP ops, and uncatalogued ops."""

    counted_flops: int
    counted_operators: tuple[str, ...]
    zero_flop_operators: tuple[str, ...]
    unsupported_operators: tuple[str, ...]

    @property
    def is_complete(self) -> bool:
        """Whether every dispatched operator had a FLOP counter."""
        return not self.unsupported_operators


@dataclass(frozen=True)
class ProfileResult:
    """Results from one model profiling run."""

    parameter_count: int
    flop_report: FlopReport
    latency_ms: float
    peak_memory_bytes: int | None
    device: str
    precision: str
    input_shape: tuple[int, ...]
    warmup_iterations: int
    measured_iterations: int


class _TrackingFlopCounterMode(FlopCounterMode):
    """FlopCounterMode variant that records operators missing from its registry."""

    _ZERO_FLOP_OPERATORS = {"aten.t", "aten.view"}

    def __init__(self) -> None:
        super().__init__(display=False)
        self.counted_operators: set[str] = set()
        self.zero_flop_operators: set[str] = set()
        self.unsupported_operators: set[str] = set()

    def _count_flops(
        self,
        func_packet: Any,
        out: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        operator_name = str(func_packet)
        if func_packet in self.flop_registry:
            self.counted_operators.add(operator_name)
        elif operator_name in self._ZERO_FLOP_OPERATORS:
            self.zero_flop_operators.add(operator_name)
        else:
            self.unsupported_operators.add(operator_name)
        return super()._count_flops(func_packet, out, args, kwargs)


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return resolved


def _resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        if device.type == "cpu":
            raise ValueError("fp16 profiling on CPU is not supported by this utility.")
        return torch.float16
    raise ValueError("precision must be one of: auto, fp32, fp16")


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable and frozen parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def count_flops(model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> FlopReport:
    """Count registered FLOPs and explicitly report unsupported operators."""
    # PyTorch 2.5's ModuleTracker tries to attach a backward hook to views
    # of trainable query embeddings, even under no_grad. Temporarily disable
    # gradients without replacing shared parameters or unfreezing frozen ones.
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        for parameter in trainable:
            parameter.requires_grad_(False)
        with torch.no_grad(), _TrackingFlopCounterMode() as counter:
            model(*inputs)
    finally:
        for parameter in trainable:
            parameter.requires_grad_(True)

    return FlopReport(
        counted_flops=counter.get_total_flops(),
        counted_operators=tuple(sorted(counter.counted_operators)),
        zero_flop_operators=tuple(sorted(counter.zero_flop_operators)),
        unsupported_operators=tuple(sorted(counter.unsupported_operators)),
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    device: torch.device,
    warmup_iterations: int,
    measured_iterations: int,
) -> float:
    """Measure mean forward latency in milliseconds."""
    if warmup_iterations < 0 or measured_iterations <= 0:
        raise ValueError(
            "warmup_iterations must be non-negative and measured_iterations positive."
        )

    with torch.no_grad():
        for _ in range(warmup_iterations):
            model(*inputs)

        _synchronize(device)
        started_at = time.perf_counter()
        for _ in range(measured_iterations):
            model(*inputs)
        _synchronize(device)

    return (time.perf_counter() - started_at) * 1000.0 / measured_iterations


def profile_model(
    model: nn.Module,
    input_shape: tuple[int, ...],
    *,
    device: torch.device | str | None = None,
    precision: str = "auto",
    warmup_iterations: int = 50,
    measured_iterations: int = 200,
) -> ProfileResult:
    """Profile a model without training or CUDA extension requirements."""
    if any(d <= 0 for d in input_shape):
        raise ValueError("input_shape must contain only positive dimensions.")

    resolved_device = _resolve_device(device)
    dtype = _resolve_dtype(precision, resolved_device)
    model = model.to(device=resolved_device, dtype=dtype).eval()
    inputs = (torch.randn(input_shape, device=resolved_device, dtype=dtype),)

    flop_report = count_flops(model, inputs)
    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)
    latency_ms = measure_latency(
        model,
        inputs,
        resolved_device,
        warmup_iterations,
        measured_iterations,
    )
    peak_memory_bytes = (
        torch.cuda.max_memory_allocated(resolved_device)
        if resolved_device.type == "cuda"
        else None
    )

    return ProfileResult(
        parameter_count=count_parameters(model),
        flop_report=flop_report,
        latency_ms=latency_ms,
        peak_memory_bytes=peak_memory_bytes,
        device=str(resolved_device),
        precision="fp16" if dtype == torch.float16 else "fp32",
        input_shape=input_shape,
        warmup_iterations=warmup_iterations,
        measured_iterations=measured_iterations,
    )


def profile_after_eval(
    model: nn.Module,
    pixels: torch.Tensor,
    output: Path,
    *,
    run_id: str,
    epoch: int,
    warmup: int = 50,
    iterations: int = 200,
) -> dict:
    """Append one forward-only profile using an actual eval image.

    Record training and evaluation peaks before calling this function. No
    conversion of model parameters to half, synthetic inputs, or labels.
    """
    if model.training:
        raise ValueError("Call profile_after_eval in eval mode")
    device = pixels.device
    cuda = device.type == "cuda"
    inputs = (pixels,)
    with torch.no_grad(), torch.autocast(device.type, enabled=cuda):
        flops = count_flops(model, inputs)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        latency = measure_latency(model, inputs, device, warmup, iterations)
    row = {
        "run_id": run_id,
        "epoch": epoch,
        "model": type(model).__name__,
        "device": torch.cuda.get_device_name(device) if cuda else str(device),
        "precision": "amp_fp16" if cuda else "fp32",
        "input_shape": "x".join(map(str, pixels.shape)),
        "parameter_count": count_parameters(model),
        "counted_flops": flops.counted_flops,
        "flops_complete": flops.is_complete,
        "counted_operators": "|".join(flops.counted_operators),
        "unsupported_operators": "|".join(flops.unsupported_operators),
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "latency_ms": latency,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else "",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = output.is_file() and output.stat().st_size > 0
    if existing:
        with output.open(encoding="utf-8", newline="") as stream:
            if next(csv.reader(stream)) != list(row):
                raise ValueError("Refusing to append a mismatched profile schema")
    with output.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not existing:
            writer.writeheader()
        writer.writerow(row)
    return row
