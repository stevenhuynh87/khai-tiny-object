"""Convert VisDrone2019-DET train/val annotations to COCO-style JSON."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def relative_annotation_path(path: Path, dataset_root: Path) -> str:
    """Express report paths relative to --dataset-root, including sibling output."""
    try:
        return Path(os.path.relpath(path.resolve(), dataset_root.resolve())).as_posix()
    except ValueError as error:
        raise ValueError(
            "Dataset and COCO output must be on the same drive."
        ) from error


def main() -> None:
    from src.datasets.visdrone import convert_visdrone_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Root containing VisDrone2019-DET-train/ and -val/ directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/visdrone-coco/annotations"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/visdrone_conversion_report.json"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val"),
        default=("train", "val"),
    )
    args = parser.parse_args()
    relative_annotation_path(args.output_dir, args.dataset_root)
    reports = []
    for split in args.splits:
        report = convert_visdrone_split(
            args.dataset_root / f"VisDrone2019-DET-{split}",
            split,
            args.output_dir,
        )
        report["annotation_file"] = relative_annotation_path(
            Path(report["annotation_file"]), args.dataset_root
        )
        reports.append(report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    for report in reports:
        print(
            f"{report['split']}: images={report['images']}, "
            f"valid={report['valid_annotations']}, "
            f"ignored={report['ignored_annotations']}, "
            f"invalid={report['invalid_annotations']}, "
            f"missing_labels={report['missing_annotation_files']}"
        )
    print(f"Conversion report saved to {args.report}")


if __name__ == "__main__":
    main()
