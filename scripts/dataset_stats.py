"""Compute VisDrone box-size statistics from converted COCO annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.datasets.visdrone import summarize_coco, write_stats_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=Path("data/visdrone-coco/annotations"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/visdrone_stats.csv"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val"),
        default=("train", "val"),
        help="Splits to summarize; defaults to train and val.",
    )
    args = parser.parse_args()

    rows = []
    for split in args.splits:
        annotation_path = args.annotations_dir / f"instances_visdrone_{split}.json"
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        rows.append(summarize_coco(coco, split))
    write_stats_csv(rows, args.output)
    for row in rows:
        print(
            f"{row['split']}: images={row['images']}, "
            f"valid_objects={row['valid_objects']}, "
            f"<8px={row['count_<8']} ({row['percent_<8']:.2f}%), "
            f"8-16px={row['count_8-16']} ({row['percent_8-16']:.2f}%), "
            f"16-32px={row['count_16-32']} ({row['percent_16-32']:.2f}%)"
        )
    print(f"Statistics saved to {args.output}")


if __name__ == "__main__":
    main()
