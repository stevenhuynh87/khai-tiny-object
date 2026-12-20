"""Write a deterministic annotation review set and an optional source manifest."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def review_row(
    output_index: int,
    image: dict[str, Any],
    positives: list[dict[str, Any]],
    ignored: list[dict[str, Any]],
) -> dict[str, Any]:
    """Record annotation evidence; truncation flags are not conversion errors."""
    width, height = image["width"], image["height"]

    def edge_distance(annotation: dict[str, Any]) -> float:
        x, y, w, h = annotation["bbox"]
        return min(x, y, width - x - w, height - y - h)

    return {
        "review_file": f"review_{output_index:02d}.jpg",
        "image_id": image["id"],
        "source_file": image["file_name"],
        "width": width,
        "height": height,
        "valid_boxes": len(positives),
        "ignored_boxes": len(ignored),
        "category_0_regions": sum(a["category_id"] == 0 for a in ignored),
        "score_zero_foreground": sum(
            1 <= a["category_id"] <= 10 and a["score"] == 0 for a in ignored
        ),
        "truncated_positive_boxes": sum(a["truncation"] != 0 for a in positives),
        "edge_touching_positive_boxes": sum(edge_distance(a) == 0 for a in positives),
        "within_2px_of_edge_positive_boxes": sum(
            0 <= edge_distance(a) <= 2 for a in positives
        ),
        "out_of_bounds_positive_boxes": sum(edge_distance(a) < 0 for a in positives),
    }


def main() -> None:
    from src.datasets.visdrone import VISDRONE_CLASSES, VisDroneCocoDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-file", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/visdrone_review"),
    )
    parser.add_argument("--manifest", type=Path, help="Optional CSV source manifest.")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive.")

    dataset = VisDroneCocoDataset(args.annotation_file, args.image_root)
    eligible = [
        index
        for index, image in enumerate(dataset.images)
        if dataset.annotations_by_image[int(image["id"])]
    ]
    if len(eligible) < args.limit:
        raise RuntimeError(
            f"Need {args.limit} images with valid boxes; found {len(eligible)}."
        )
    selected = random.Random(args.seed).sample(eligible, args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for output_index, dataset_index in enumerate(selected, start=1):
        image_record = dataset.images[dataset_index]
        image_path = args.image_root / image_record["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if image.size != (image_record["width"], image_record["height"]):
            raise ValueError(f"Image shape differs from COCO record: {image_path}")
        draw = ImageDraw.Draw(image)
        image_id = int(image_record["id"])
        positives = dataset.annotations_by_image[image_id]
        ignored = dataset.ignored_by_image[image_id]
        for annotation in positives:
            x, y, width, height = annotation["bbox"]
            label = VISDRONE_CLASSES[annotation["category_id"]]
            draw.rectangle((x, y, x + width, y + height), outline="lime", width=2)
            draw.text((x, max(0, y - 12)), label, fill="lime")
        for annotation in ignored:
            x, y, width, height = annotation["bbox"]
            draw.rectangle((x, y, x + width, y + height), outline="orange", width=2)
            draw.text((x, max(0, y - 12)), annotation["ignore_reason"], fill="orange")
        review_file = args.output_dir / f"review_{output_index:02d}.jpg"
        image.save(review_file, quality=92)
        rows.append(review_row(output_index, image_record, positives, ignored))

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Source manifest saved to {args.manifest}")
    print(f"Saved {len(selected)} annotated review images to {args.output_dir}")


if __name__ == "__main__":
    main()
