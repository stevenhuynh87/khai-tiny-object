"""Measure VisDrone positive box sizes at a proposed model input resolution."""

from __future__ import annotations

import math
from statistics import fmean, median
from typing import Any

SIZE_BINS = ("<8", "8-16", "16-32", ">=32")


def resized_shape(width: int, height: int, longest: int) -> tuple[int, int]:
    """Cap the longest edge, preserve aspect ratio, and round half up.

    No upsampling, cropping, or geometric changes due to padding. The rounded
    integer shape determines the actual horizontal and vertical scale factors.
    """
    if min(width, height, longest) <= 0:
        raise ValueError("Image dimensions and resize limit must be positive.")
    old_longest = max(width, height)
    if old_longest <= longest:
        return width, height

    def scale(value: int) -> int:
        return max(1, (2 * value * longest + old_longest) // (2 * old_longest))

    return scale(width), scale(height)


def summarize_resized(coco: dict[str, Any], split: str, longest: int) -> dict[str, Any]:
    """Count each valid positive GT exactly once using half-open size bins."""
    scales = {}
    for image in coco["images"]:
        width, height = image["width"], image["height"]
        new_width, new_height = resized_shape(width, height, longest)
        scales[image["id"]] = (new_width * new_height, width * height)
    counts = dict.fromkeys(SIZE_BINS, 0)
    sizes = []
    for annotation in coco["annotations"]:
        width, height = annotation["bbox"][2:4]
        if min(width, height) <= 0:
            raise ValueError("Unexpected non-positive box in positive annotations.")
        numerator, denominator = scales[annotation["image_id"]]
        scaled_area_numerator = width * height * numerator
        sizes.append(math.sqrt(scaled_area_numerator / denominator))
        # Compare squared thresholds without introducing sqrt boundary error.
        if scaled_area_numerator < 8**2 * denominator:
            name = "<8"
        elif scaled_area_numerator < 16**2 * denominator:
            name = "8-16"
        elif scaled_area_numerator < 32**2 * denominator:
            name = "16-32"
        else:
            name = ">=32"
        counts[name] += 1
    total = len(sizes)
    row = {
        "split": split,
        "resize_longest_px": longest,
        "images": len(coco["images"]),
        "valid_objects": total,
        "ignored_objects": len(coco.get("ignored_annotations", [])),
        "invalid_annotations": len(coco.get("invalid_annotations", [])),
        "mean_geometric_side_px": fmean(sizes) if sizes else 0.0,
        "median_geometric_side_px": median(sizes) if sizes else 0.0,
    }
    for name in SIZE_BINS:
        row[f"count_{name}"] = counts[name]
        row[f"percent_{name}"] = 100 * counts[name] / total if total else 0.0
    return row
