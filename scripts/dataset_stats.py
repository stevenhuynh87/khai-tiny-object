"""Compute original or model-input VisDrone box-size statistics from COCO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.datasets.visdrone import summarize_coco, write_stats_csv
from src.datasets.visdrone_resize import summarize_resized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=Path("data/visdrone-coco/annotations"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val"),
        default=("train", "val"),
    )
    parser.add_argument(
        "--resize-longest",
        nargs="+",
        type=int,
        help="Longest-edge caps in pixels, no upsampling (e.g. 640 800).",
    )
    args = parser.parse_args()
    if args.resize_longest and min(args.resize_longest) <= 0:
        parser.error("--resize-longest requires positive integers")
    output = args.output or Path(
        "results/visdrone_stats_resized.csv"
        if args.resize_longest
        else "results/visdrone_stats.csv"
    )
    if (
        args.resize_longest
        and output.resolve() == Path("results/visdrone_stats.csv").resolve()
    ):
        parser.error("Use a separate output CSV for resized statistics")
    rows = []
    for split in args.splits:
        path = args.annotations_dir / f"instances_visdrone_{split}.json"
        coco = json.loads(path.read_text(encoding="utf-8"))
        if args.resize_longest:
            rows.extend(
                summarize_resized(coco, split, size) for size in args.resize_longest
            )
        else:
            rows.append(summarize_coco(coco, split))
    write_stats_csv(rows, output)
    for row in rows:
        resolution = row.get("resize_longest_px", "original")
        print(
            f"{row['split']} ({resolution}): images={row['images']}, "
            f"valid_objects={row['valid_objects']}, "
            f"<8px={row['count_<8']} ({row['percent_<8']:.2f}%), "
            f"8-16px={row['count_8-16']} ({row['percent_8-16']:.2f}%), "
            f"16-32px={row['count_16-32']} ({row['percent_16-32']:.2f}%), "
            f">=32px={row['count_>=32']} ({row['percent_>=32']:.2f}%)"
        )
    print(f"Statistics saved to {output}")


if __name__ == "__main__":
    main()
