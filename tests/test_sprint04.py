"""Local, offline Sprint 04 tests. No weights or dataset required."""

import csv

import pytest
import torch
from transformers.loss.loss_deformable_detr import DeformableDetrForObjectDetectionLoss
from transformers.models.deformable_detr.modeling_deformable_detr import (
    DeformableDetrConfig,
    MultiScaleDeformableAttention,
)

from src.sprint04 import decode, prepare, smoke_indices, to_model, to_visdrone
from src.utils.profile import count_flops, profile_after_eval


def test_foreground_roundtrip():
    ids = torch.arange(1, 11)
    assert torch.equal(to_model(ids), torch.arange(10))
    assert torch.equal(to_visdrone(to_model(ids)), ids)
    assert to_visdrone(to_model(ids[:0])).numel() == 0


@pytest.mark.parametrize(
    ("fn", "bad"),
    [
        (to_model, -1),
        (to_model, 0),
        (to_model, 11),
        (to_visdrone, -1),
        (to_visdrone, 10),
        (to_visdrone, 11),
    ],
)
def test_foreground_bounds(fn, bad):
    with pytest.raises(ValueError):
        fn(torch.tensor([bad]))


@pytest.mark.parametrize("fn", [to_model, to_visdrone])
def test_invalid_label_type(fn):
    for value in (torch.tensor([1.5]), torch.tensor([[1]]), torch.tensor([True])):
        with pytest.raises(TypeError):
            fn(value)


def test_geometry_and_ignore_preservation():
    target = {
        "orig_size": torch.tensor([11, 20]),
        "boxes": torch.tensor([[0.0, 1, 10, 11]]),
        "labels": torch.tensor([10]),
        "ignore_boxes": torch.tensor([[0.0, 1, 1, 2]]),
    }
    x, label = prepare(torch.zeros(3, 11, 20), target, 10)
    assert x.shape == (1, 3, 6, 10)
    assert label["class_labels"].tolist() == [9]
    assert target["labels"].tolist() == [10]
    assert target["ignore_boxes"].shape == (1, 4)
    logits = torch.arange(10.0)[None]
    _, ids, boxes = decode(logits, label["boxes"], [11, 20])
    torch.testing.assert_close(boxes, target["boxes"])
    assert ids.tolist() == [10]
    with pytest.raises(ValueError):
        prepare(torch.zeros(3, 10, 20), target, 10)


def test_empty_target():
    x, label = prepare(
        torch.ones(3, 3, 4),
        {
            "orig_size": torch.tensor([3, 4]),
            "boxes": torch.empty(0, 4),
            "labels": torch.empty(0, dtype=torch.long),
        },
        640,
    )
    assert x.shape == (1, 3, 3, 4)
    assert label["boxes"].shape == (0, 4)


@pytest.mark.parametrize(("n", "expected"), [(6471, 324), (548, 28)])
def test_smoke_subset(n, expected):
    images = [{"id": i + 1} for i in range(n)]
    indices = smoke_indices(images, 2025)
    assert len(set(indices)) == len(indices) == expected
    assert indices == smoke_indices(images, 2025)
    assert indices != smoke_indices(images, 2026)


@pytest.mark.parametrize("category", range(1, 11))
def test_matching_gradient_for_each_foreground_logit(category):
    config = DeformableDetrConfig(num_labels=10, auxiliary_loss=False)
    logits = torch.zeros(1, 1, 10, requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    targets = [{"class_labels": to_model(torch.tensor([category])), "boxes": boxes[0]}]
    loss, _, _ = DeformableDetrForObjectDetectionLoss(
        logits, targets, logits.device, boxes, config
    )
    loss.backward()
    assert torch.isfinite(loss)
    selected = torch.arange(10) == category - 1
    assert (logits.grad[0, 0, selected] < 0).all()
    assert (logits.grad[0, 0, ~selected] > 0).all()


def test_seed_sample_is_stable_under_json_reordering():
    rows = [{"id": i * 3 + 7} for i in range(100)]
    reverse = rows[::-1]
    expected = [rows[i]["id"] for i in smoke_indices(rows, 2025)]
    observed = [reverse[i]["id"] for i in smoke_indices(reverse, 2025)]
    assert expected == observed


def test_reject_invalid_geometry_and_pixels():
    target = {
        "orig_size": torch.tensor([12, 20]),
        "labels": torch.tensor([1]),
        "boxes": torch.tensor([[0, 0, 10, 10]]),
    }
    with pytest.raises(ValueError, match="RGB"):
        prepare(torch.zeros(1, 12, 20), target, 10)
    with pytest.raises(ValueError, match="XYXY"):
        prepare(torch.zeros(3, 12, 20), target, 10)
    for width in (0.0, -1.0, float("nan")):
        target["boxes"] = torch.tensor([[0, 0, width, 5]])
        with pytest.raises(ValueError, match="Invalid positive"):
            prepare(torch.zeros(3, 12, 20), target, 10)


def test_reject_bad_prediction_before_reporting():
    logits = torch.zeros(2, 10)
    boxes = torch.ones(2, 4)
    with pytest.raises(ValueError, match="ten foreground"):
        decode(torch.zeros(2, 11), boxes, [120, 240])
    with pytest.raises(ValueError, match="one CXCYWH"):
        decode(logits, boxes[:1], [120, 240])
    with pytest.raises(FloatingPointError):
        decode(logits, boxes * float("nan"), [120, 240])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_attention_backend(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(2025)
    shapes = [(4, 4), (2, 2)]
    value = torch.randn(1, 20, 2, 8, device=device, requires_grad=True)
    coords = torch.rand(1, 5, 2, 2, 4, 2, device=device, requires_grad=True)
    weights = torch.rand(1, 5, 2, 2, 4, device=device, requires_grad=True)
    with torch.autograd.profiler.profile(use_cuda=False) as prof:
        out = MultiScaleDeformableAttention()(
            value,
            torch.tensor(shapes, device=device),
            shapes,
            torch.tensor([0, 16], device=device),
            coords,
            weights,
            64,
        )
        out.square().mean().backward()
    events = {event.name for event in prof.function_events}
    seen = sorted(name for name in events if "aten::grid_sampler" in name)
    print(device, "forward/backward", seen)
    assert "aten::grid_sampler_2d" in seen
    assert "aten::grid_sampler_2d_backward" in seen
    for tensor in (value, coords, weights):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


class QueryProbe(torch.nn.Module):
    """Parameter views and reused layers trigger the DETR profiler edge case."""

    def __init__(self):
        super().__init__()
        self.queries = torch.nn.Embedding(4, 8)
        head = torch.nn.Linear(4, 4)
        head.bias.requires_grad_(False)
        self.heads = torch.nn.ModuleList([head, head])

    def forward(self, x):
        query, _ = self.queries.weight.split(4, dim=-1)
        return self.heads[1](self.heads[0](query.unsqueeze(0)) + x)


def test_eval_profiles_append_and_preserve_state(tmp_path):
    model = QueryProbe().eval()
    x = torch.zeros(1, 4, 4)
    path = tmp_path / "profile.csv"
    params = [(id(p), p.requires_grad, p.dtype) for p in model.parameters()]
    before = model(x).detach()
    for epoch in (1, 2):
        profile_after_eval(
            model, x, path, run_id="probe", epoch=epoch, warmup=0, iterations=1
        )
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert all(int(r["counted_flops"]) == 256 for r in rows)
    assert all(int(r["parameter_count"]) == 52 for r in rows)
    assert all(float(r["latency_ms"]) > 0 for r in rows)
    assert not model.training
    assert params == [(id(p), p.requires_grad, p.dtype) for p in model.parameters()]
    torch.testing.assert_close(model(x), before)
    model(x).sum().backward()
    assert model.queries.weight.grad is not None
    assert model.heads[0].bias.grad is None


def test_profiler_restores_trainable_weights_on_exception():
    model = QueryProbe().eval()
    flags = [p.requires_grad for p in model.parameters()]
    with pytest.raises(RuntimeError):
        count_flops(model, (torch.zeros(2, 3),))
    assert [p.requires_grad for p in model.parameters()] == flags


def test_profile_refuses_incompatible_csv(tmp_path):
    path = tmp_path / "profile.csv"
    path.write_text("old_header\n", encoding="utf8")
    with pytest.raises(ValueError, match="mismatched"):
        profile_after_eval(
            QueryProbe().eval(),
            torch.zeros(1, 4, 4),
            path,
            run_id="probe",
            epoch=1,
            warmup=0,
            iterations=1,
        )
    assert path.read_text(encoding="utf8") == "old_header\n"
