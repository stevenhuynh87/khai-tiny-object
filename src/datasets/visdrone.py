"""VisDrone2019-DET conversion, statistics, and COCO-style loading."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}
SIZE_BIN_NAMES = ("<8", "8-16", "16-32", ">=32")


def _parse_annotation_line(
    line: str,
    *,
    image_name: str,
    line_number: int,
    image_width: int,
    image_height: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    raw = line.strip().rstrip(",")
    try:
        values = [int(value.strip()) for value in next(csv.reader([raw]))]
    except (ValueError, StopIteration):
        values = []

    if len(values) != 8:
        return None, {
            "file_name": image_name,
            "line_number": line_number,
            "raw": raw,
            "reason": "expected_eight_integer_fields",
        }

    x, y, width, height, score, category_id, truncation, occlusion = values
    invalid_reason = None
    if width <= 0 or height <= 0:
        invalid_reason = "non_positive_box_size"
    elif x < 0 or y < 0 or x + width > image_width or y + height > image_height:
        invalid_reason = "box_outside_image"
    elif score not in (0, 1):
        invalid_reason = "invalid_score"
    elif category_id not in range(12):
        invalid_reason = "invalid_category_id"
    elif truncation not in (0, 1):
        invalid_reason = "invalid_truncation"
    elif occlusion not in (0, 1, 2):
        invalid_reason = "invalid_occlusion"

    if invalid_reason:
        return None, {
            "file_name": image_name,
            "line_number": line_number,
            "raw": raw,
            "reason": invalid_reason,
        }

    annotation = {
        "bbox": [x, y, width, height],
        "area": width * height,
        "category_id": category_id,
        "score": score,
        "truncation": truncation,
        "occlusion": occlusion,
    }
    return annotation, None


def convert_visdrone_split(
    split_directory: Path,
    split_name: str,
    output_directory: Path,
) -> dict[str, Any]:
    """Convert one official split, preserving ignored and invalid rows."""
    images_directory = split_directory / "images"
    annotations_directory = split_directory / "annotations"
    if not images_directory.is_dir() or not annotations_directory.is_dir():
        raise FileNotFoundError(
            f"Expected images/ and annotations/ under {split_directory}"
        )

    image_paths = sorted(
        path
        for path in images_directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ignored_annotations: list[dict[str, Any]] = []
    invalid_annotations: list[dict[str, Any]] = []
    missing_annotation_files: list[str] = []
    next_annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            image_width, image_height = image.size
            image.verify()
        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": image_width,
                "height": image_height,
            }
        )
        annotation_path = annotations_directory / f"{image_path.stem}.txt"
        if not annotation_path.is_file():
            missing_annotation_files.append(image_path.name)
            continue

        with annotation_path.open("r", encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                parsed, invalid = _parse_annotation_line(
                    line,
                    image_name=image_path.name,
                    line_number=line_number,
                    image_width=image_width,
                    image_height=image_height,
                )
                if invalid is not None:
                    invalid_annotations.append(invalid)
                    continue
                assert parsed is not None
                category_id = parsed["category_id"]
                ignore_reason = None
                if category_id == 0:
                    ignore_reason = "ignored_region_category_0"
                elif category_id == 11:
                    ignore_reason = "others_category_11"
                elif parsed["score"] == 0:
                    ignore_reason = "score_zero"
                record = {
                    "id": next_annotation_id,
                    "image_id": image_id,
                    "bbox": parsed["bbox"],
                    "area": parsed["area"],
                    "category_id": category_id,
                    "iscrowd": int(ignore_reason is not None),
                    "score": parsed["score"],
                    "truncation": parsed["truncation"],
                    "occlusion": parsed["occlusion"],
                }
                if ignore_reason:
                    record["ignore_reason"] = ignore_reason
                    ignored_annotations.append(record)
                else:
                    annotations.append(record)
                next_annotation_id += 1

    coco = {
        "info": {
            "description": "VisDrone2019-DET converted to COCO bbox format",
            "source": "https://github.com/VisDrone/VisDrone-Dataset",
            "split": split_name,
        },
        "images": images,
        "annotations": annotations,
        "ignored_annotations": ignored_annotations,
        "invalid_annotations": invalid_annotations,
        "categories": [
            {"id": category_id, "name": name, "supercategory": "object"}
            for category_id, name in VISDRONE_CLASSES.items()
        ],
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / f"instances_visdrone_{split_name}.json"
    output_path.write_text(
        json.dumps(coco, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "split": split_name,
        "images": len(images),
        "valid_annotations": len(annotations),
        "ignored_annotations": len(ignored_annotations),
        "invalid_annotations": len(invalid_annotations),
        "missing_annotation_files": len(missing_annotation_files),
        "invalid_reasons": dict(
            sorted(Counter(item["reason"] for item in invalid_annotations).items())
        ),
        "missing_annotation_file_names": missing_annotation_files,
        "annotation_file": str(output_path),
    }


def summarize_coco(coco: dict[str, Any], split_name: str) -> dict[str, Any]:
    """Summarize valid GT boxes by geometric-mean side length in pixels."""
    counts = Counter({name: 0 for name in SIZE_BIN_NAMES})
    side_lengths: list[float] = []
    for annotation in coco["annotations"]:
        width, height = annotation["bbox"][2:4]
        side_length = math.sqrt(float(width) * float(height))
        side_lengths.append(side_length)
        if side_length < 8:
            counts["<8"] += 1
        elif side_length < 16:
            counts["8-16"] += 1
        elif side_length < 32:
            counts["16-32"] += 1
        else:
            counts[">=32"] += 1

    object_count = len(side_lengths)
    summary: dict[str, Any] = {
        "split": split_name,
        "images": len(coco["images"]),
        "valid_objects": object_count,
        "ignored_objects": len(coco.get("ignored_annotations", [])),
        "invalid_annotations": len(coco.get("invalid_annotations", [])),
        "mean_geometric_side_px": (
            sum(side_lengths) / object_count if object_count else 0.0
        ),
        "median_geometric_side_px": (
            float(np.median(side_lengths)) if object_count else 0.0
        ),
    }
    for bin_name in SIZE_BIN_NAMES:
        summary[f"count_{bin_name}"] = counts[bin_name]
        summary[f"percent_{bin_name}"] = (
            100.0 * counts[bin_name] / object_count if object_count else 0.0
        )
    return summary


class VisDroneCocoDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    """Load COCO-converted VisDrone images and keep ignored boxes separate."""

    def __init__(
        self,
        annotation_file: Path,
        image_root: Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.image_root = Path(image_root)
        self.data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.images = self.data["images"]
        self.annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.ignored_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in self.data["annotations"]:
            self.annotations_by_image[int(annotation["image_id"])].append(annotation)
        for annotation in self.data.get("ignored_annotations", []):
            self.ignored_by_image[int(annotation["image_id"])].append(annotation)
        self.transform = transform or self._to_tensor

    @staticmethod
    def _to_tensor(image: Image.Image) -> torch.Tensor:
        array = np.array(image, dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)

    @staticmethod
    def _xywh_to_xyxy(annotations: list[dict[str, Any]]) -> torch.Tensor:
        boxes = [
            [
                box[0],
                box[1],
                box[0] + box[2],
                box[1] + box[3],
            ]
            for annotation in annotations
            if (box := annotation["bbox"])
        ]
        return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_record = self.images[index]
        image_path = self.image_root / image_record["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image_id = int(image_record["id"])
        annotations = self.annotations_by_image[image_id]
        ignored = self.ignored_by_image[image_id]
        target = {
            "boxes": self._xywh_to_xyxy(annotations),
            "labels": torch.tensor(
                [item["category_id"] for item in annotations],
                dtype=torch.int64,
            ),
            "ignore_boxes": self._xywh_to_xyxy(ignored),
            "ignore_category_ids": torch.tensor(
                [item["category_id"] for item in ignored],
                dtype=torch.int64,
            ),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "orig_size": torch.tensor(
                [image_record["height"], image_record["width"]],
                dtype=torch.int64,
            ),
        }
        return self.transform(image), target


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[tuple[torch.Tensor, ...], tuple[dict[str, torch.Tensor], ...]]:
    """Keep variable-size images and targets as per-sample tuples."""
    images, targets = zip(*batch)
    return images, targets


def make_visdrone_dataloader(
    annotation_file: Path,
    image_root: Path,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader[Any]:
    """Create a detection DataLoader with a variable-size-safe collate function."""
    dataset = VisDroneCocoDataset(annotation_file, image_root)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )


def write_stats_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write split-level size statistics to a compact CSV."""
    if not rows:
        raise ValueError("No split statistics were provided.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
