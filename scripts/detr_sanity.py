"""Run pretrained DETR inference on ten local images and draw detections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "results" / "sanity"
MODEL_NAME = "facebook/detr-resnet-50"
MODEL_REVISION = "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
SCORE_THRESHOLD = 0.7


def find_images(image_root: Path, limit: int = 10) -> list[Path]:
    """Find image files while excluding annotation directories and archives."""
    candidates = sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and "complete_annotations" not in path.parts
    )
    if len(candidates) < limit:
        raise RuntimeError(
            f"Expected at least {limit} images, found {len(candidates)}."
        )
    return candidates[:limit]


def draw_detections(
    image: Image.Image,
    boxes: list[list[float]],
    labels: list[str],
    scores: list[float],
) -> Image.Image:
    """Draw thresholded detections without modifying the source image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for box, label, score in zip(boxes, labels, scores):
        x_min, y_min, x_max, y_max = box
        draw.rectangle((x_min, y_min, x_max, y_max), outline="red", width=2)
        draw.text((x_min, max(0, y_min - 12)), f"{label} {score:.2f}", fill="red")
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Directory containing local input images.",
    )
    args = parser.parse_args()
    try:
        from transformers import AutoImageProcessor, DetrForObjectDetection
    except ImportError as error:
        raise RuntimeError(
            "DETR sanity requires transformers; install the pinned project dependency."
        ) from error

    processor = AutoImageProcessor.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    )
    model = DetrForObjectDetection.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    ).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for image_path in find_images(args.image_root):
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=device)
        detections = processor.post_process_object_detection(
            outputs,
            threshold=SCORE_THRESHOLD,
            target_sizes=target_sizes,
        )[0]
        boxes = detections["boxes"].cpu().tolist()
        scores = detections["scores"].cpu().tolist()
        labels = [
            model.config.id2label[int(label)]
            for label in detections["labels"].cpu().tolist()
        ]
        output_path = OUTPUT_ROOT / f"{image_path.stem}_detr.png"
        draw_detections(image, boxes, labels, scores).save(output_path)
        records.append(
            {
                "input": str(image_path),
                "output": str(output_path),
                "detections": len(boxes),
                "device": str(device),
                "model": MODEL_NAME,
                "model_revision": MODEL_REVISION,
                "score_threshold": SCORE_THRESHOLD,
            }
        )

    metadata_path = OUTPUT_ROOT / "metadata.json"
    metadata_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Processed {len(records)} images with {MODEL_NAME} on {device}.")
    print(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
