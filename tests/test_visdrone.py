"""Tests for VisDrone conversion, scale bins, and dataloading."""

from __future__ import annotations

import json

import torch
from PIL import Image

from src.datasets.visdrone import (
    VisDroneCocoDataset,
    convert_visdrone_split,
    summarize_coco,
)


def _write_tiny_split(root) -> tuple[object, object]:
    split_directory = root / "VisDrone2019-DET-train"
    images_directory = split_directory / "images"
    annotations_directory = split_directory / "annotations"
    images_directory.mkdir(parents=True)
    annotations_directory.mkdir()
    Image.new("RGB", (10, 10), color="white").save(images_directory / "sample.jpg")
    (annotations_directory / "sample.txt").write_text(
        "\n".join(
            [
                "1,2,3,4,1,4,0,0",
                "0,0,5,5,0,0,0,0",
                "1,1,2,2,1,11,0,0",
                "2,2,1,1,0,2,0,0",
                "9,1,2,2,1,4,0,0",
            ]
        ),
        encoding="utf-8",
    )
    output_directory = root / "converted"
    report = convert_visdrone_split(
        split_directory,
        "train",
        output_directory,
    )
    return output_directory / "instances_visdrone_train.json", report


def test_conversion_keeps_ignored_and_invalid_rows_out_of_positives(tmp_path) -> None:
    annotation_file, report = _write_tiny_split(tmp_path)
    coco = json.loads(annotation_file.read_text(encoding="utf-8"))

    assert report["images"] == 1
    assert report["valid_annotations"] == 1
    assert report["ignored_annotations"] == 3
    assert report["invalid_annotations"] == 1
    assert [item["category_id"] for item in coco["annotations"]] == [4]
    assert {item["category_id"] for item in coco["ignored_annotations"]} == {
        0,
        2,
        11,
    }
    assert coco["invalid_annotations"][0]["reason"] == "box_outside_image"


def test_dataloader_returns_xyxy_and_separate_ignore_boxes(tmp_path) -> None:
    annotation_file, _ = _write_tiny_split(tmp_path)
    dataset = VisDroneCocoDataset(
        annotation_file,
        tmp_path / "VisDrone2019-DET-train" / "images",
    )

    image, target = dataset[0]

    assert image.shape == (3, 10, 10)
    assert image.dtype == torch.float32
    assert torch.equal(target["boxes"], torch.tensor([[1.0, 2.0, 4.0, 6.0]]))
    assert target["labels"].tolist() == [4]
    assert target["ignore_boxes"].shape == (3, 4)
    assert set(target["ignore_category_ids"].tolist()) == {0, 2, 11}


def test_size_bins_use_geometric_mean_side_and_half_open_edges() -> None:
    annotations = [
        {"bbox": [0, 0, 7, 7]},
        {"bbox": [0, 0, 8, 8]},
        {"bbox": [0, 0, 16, 16]},
        {"bbox": [0, 0, 32, 32]},
    ]
    summary = summarize_coco(
        {
            "images": [{}, {}],
            "annotations": annotations,
            "ignored_annotations": [{}],
            "invalid_annotations": [{}, {}],
        },
        "train",
    )

    assert summary["images"] == 2
    assert summary["valid_objects"] == 4
    assert summary["ignored_objects"] == 1
    assert summary["invalid_annotations"] == 2
    assert summary["count_<8"] == 1
    assert summary["count_8-16"] == 1
    assert summary["count_16-32"] == 1
    assert summary["count_>=32"] == 1
    percentage_total = sum(
        summary[f"percent_{name}"] for name in ("<8", "8-16", "16-32", ">=32")
    )
    assert percentage_total == 100
