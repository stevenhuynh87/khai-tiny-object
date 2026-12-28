"""Audit the small Sprint 04 evidence bundle without a GPU or the dataset."""

import csv
import json
import math
import statistics
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[1] / "results/sprint04/smoke_640_seed2025_r3"


def read_json(name):
    return json.loads((RUN / name).read_text(encoding="utf8"))


def rows(name):
    with (RUN / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_smoke_accounting():
    config = read_json("config.json")
    summary = read_json("summary.json")
    assert summary["smoke_pass"] and 0 < summary["wall_seconds"] < 12 * 3600
    assert config["epochs"] == config["batch"] == 1
    assert config["seed"] == 2025 and config["longest"] == 640
    assert config["detector"]["disable_custom_kernels"]
    assert not config["hub_kernels_available"]
    assert config["verified_tensors"] == 265
    for phase, total, positives in (("train", 6471, 17193), ("eval", 548, 1852)):
        phase_rows = rows(f"{phase}.csv")
        measured = read_json(f"{phase}.json")
        assert measured == summary[phase]
        assert len(phase_rows) == measured["images"] == math.ceil(total / 20)
        assert len({r["image_id"] for r in phase_rows}) == len(phase_rows)
        assert sum(int(r["targets"]) for r in phase_rows) == positives
        assert 0 < measured["peak_allocated_bytes"] <= measured["peak_reserved_bytes"]
        assert measured["peak_reserved_bytes"] <= config["total_bytes"]
        losses = [float(r["loss"]) for r in phase_rows]
        assert all(map(math.isfinite, losses))
        assert statistics.mean(losses) == pytest.approx(measured["mean_loss"])


def test_training_trace():
    train = read_json("train.json")
    trace = rows("train.csv")
    accumulation = read_json("config.json")["accumulation"]
    assert accumulation == 4 and train["skipped_updates"] == 0
    for step, row in enumerate(trace, 1):
        assert int(row["step"]) == step
        assert int(row["updates"]) == step // accumulation
    assert int(trace[-1]["updates"]) == train["updates"] == 81
    losses = [float(r["loss"]) for r in trace]
    for key, window in (("first50", losses[:50]), ("last50", losses[-50:])):
        assert statistics.mean(window) == pytest.approx(train[key])
        assert statistics.median(window) == pytest.approx(train[f"{key}_median"])
    assert train["last50"] < train["first50"]
    assert train["last50_median"] < train["first50_median"]


def test_validation_and_profile():
    validation = rows("eval.csv")
    assert int(validation[0]["image_id"]) == read_json("eval.json")["profile_image_id"]
    for row in validation:
        assert 1 <= int(row["top_category_id"]) <= 10
        assert 0 <= float(row["top_score"]) <= 1
        for start, end in (("x1", "x2"), ("y1", "y2")):
            assert 0 <= float(row[start]) < float(row[end]) < math.inf
    (profile,) = rows("profile.csv")
    recorded = read_json("summary.json")["profile"]
    assert profile == {k: str(v) for k, v in recorded.items()}
    assert profile["run_id"] == RUN.name and profile["epoch"] == "1"
    assert int(profile["parameter_count"]) > 0 and int(profile["counted_flops"]) > 0
    assert 0 < float(profile["latency_ms"]) < math.inf
    assert "aten.grid_sampler_2d" in profile["unsupported_operators"].split("|")
    assert not recorded["flops_complete"]
