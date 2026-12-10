"""Measure model parameters, counted FLOPs, latency, and peak device memory."""

from __future__ import annotations

import time
from dataclasses import dataclass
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
    with torch.no_grad(), _TrackingFlopCounterMode() as counter:
        model(*inputs)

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
