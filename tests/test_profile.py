"""Tests for the PyTorch profiler."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.utils.profile import count_flops, profile_model


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 2, kernel_size=3, bias=False)
        self.fc = nn.Linear(2, 3, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.conv(inputs))
        return self.fc(features.mean(dim=(2, 3)))


def test_count_flops_matches_manual_conv_and_linear_count() -> None:
    model = TinyModel()
    inputs = (torch.randn(1, 1, 4, 4),)

    report = count_flops(model, inputs)

    convolution_flops = 1 * 2 * 2 * 2 * (1 * 3 * 3 * 2)
    linear_flops = 2 * 3 * 2
    assert report.counted_flops == convolution_flops + linear_flops
    assert "aten.t" in report.zero_flop_operators
    assert any(
        operator.startswith("aten.mean") for operator in report.unsupported_operators
    )
    assert any(
        operator.startswith("aten.relu") for operator in report.unsupported_operators
    )
    assert not report.is_complete


def test_profile_falls_back_to_cpu_when_cuda_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = profile_model(
        TinyModel(),
        (1, 1, 4, 4),
        precision="fp32",
        warmup_iterations=1,
        measured_iterations=2,
    )

    assert result.device == "cpu"
    assert result.peak_memory_bytes is None
    assert result.latency_ms > 0


def test_explicit_cuda_device_matches_availability() -> None:
    if torch.cuda.is_available():
        result = profile_model(
            TinyModel(),
            (1, 1, 4, 4),
            device="cuda",
            precision="fp16",
            warmup_iterations=0,
            measured_iterations=1,
        )
        assert result.device == "cuda"
        assert result.peak_memory_bytes is not None
    else:
        try:
            profile_model(TinyModel(), (1, 1, 4, 4), device="cuda")
        except RuntimeError as error:
            assert "CUDA was requested" in str(error)
        else:
            raise AssertionError("CUDA request should fail when CUDA is unavailable.")
