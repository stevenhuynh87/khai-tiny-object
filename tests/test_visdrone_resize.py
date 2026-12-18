"""Tests for resize statistics without decoding images or altering source GT."""

from copy import deepcopy

import pytest

from src.datasets.visdrone_resize import resized_shape, summarize_resized


@pytest.mark.parametrize(
    ("width", "height", "limit", "expected"),
    [
        (1280, 720, 640, (640, 360)),
        (720, 1280, 800, (450, 800)),
        (300, 200, 640, (300, 200)),
        (1280, 721, 640, (640, 361)),
        (10000, 1, 640, (640, 1)),
    ],
)
def test_resize_shape(width, height, limit, expected) -> None:
    assert resized_shape(width, height, limit) == expected


def test_resize_bins_and_ignored_counts() -> None:
    coco = {
        "images": [{"id": 1, "width": 1280, "height": 640}],
        "annotations": [
            {"image_id": 1, "bbox": [0, 0, size, size]} for size in (15, 16, 32, 64)
        ],
        "ignored_annotations": [{}],
        "invalid_annotations": [{}],
    }
    original = deepcopy(coco)
    row = summarize_resized(coco, "train", 640)
    assert [row[f"count_{name}"] for name in ("<8", "8-16", "16-32", ">=32")] == [
        1,
        1,
        1,
        1,
    ]
    assert row["valid_objects"] == 4
    assert row["ignored_objects"] == row["invalid_annotations"] == 1
    assert row["mean_geometric_side_px"] == pytest.approx((7.5 + 8 + 16 + 32) / 4)
    assert coco == original


def test_resize_rejects_bad_dimensions() -> None:
    with pytest.raises(ValueError):
        resized_shape(0, 10, 640)


def test_empty_positives() -> None:
    row = summarize_resized({"images": [], "annotations": []}, "val", 800)
    assert row["valid_objects"] == row["percent_<8"] == 0
