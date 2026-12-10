"""Write a deterministic 30-image annotation review set."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

from src.datasets.visdrone import VISDRONE_CLASSES, VisDroneCocoDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-file", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/visdrone_review"),
    )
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

    for output_index, dataset_index in enumerate(selected, start=1):
        image_record = dataset.images[dataset_index]
        image_path = args.image_root / image_record["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        image_id = int(image_record["id"])
        for annotation in dataset.annotations_by_image[image_id]:
            x, y, width, height = annotation["bbox"]
            label = VISDRONE_CLASSES[annotation["category_id"]]
            draw.rectangle((x, y, x + width, y + height), outline="lime", width=2)
            draw.text((x, max(0, y - 12)), label, fill="lime")
        for annotation in dataset.ignored_by_image[image_id]:
            x, y, width, height = annotation["bbox"]
            draw.rectangle((x, y, x + width, y + height), outline="orange", width=2)
            draw.text((x, max(0, y - 12)), annotation["ignore_reason"], fill="orange")
        image.save(args.output_dir / f"review_{output_index:02d}.jpg", quality=92)

    print(f"Saved {len(selected)} annotated review images to {args.output_dir}")


if __name__ == "__main__":
    main()
