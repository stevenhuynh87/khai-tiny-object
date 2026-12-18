"""Create one compact annotated-image contact sheet from the existing QA renders.

Run AFTER scripts.visualize_visdrone. Never uploads source images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def build_contact_sheet(
    input_dir: Path,
    output_file: Path,
    *,
    columns: int = 5,
    cell_width: int = 320,
    cell_height: int = 240,
    limit: int = 30,
) -> int:
    if min(columns, cell_width, cell_height, limit) < 1:
        raise ValueError("columns, cell width/height, and limit must be positive")
    paths = sorted(input_dir.glob("review_*.jpg"))[:limit]
    if not paths:
        raise FileNotFoundError(f"No review_*.jpg files found under {input_dir}")
    rows = (len(paths) + columns - 1) // columns
    header_height = 26
    sheet = Image.new(
        "RGB",
        (columns * cell_width, rows * (cell_height + header_height)),
        color="white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        x = (index % columns) * cell_width
        y = (index // columns) * (cell_height + header_height)
        draw.text((x + 8, y + 6), path.name, fill="black")
        with Image.open(path) as original:
            # Letterbox rather than crop: bounding boxes must remain visible.
            thumbnail = ImageOps.contain(
                original.convert("RGB"), (cell_width - 8, cell_height - 8)
            )
        ox = x + (cell_width - thumbnail.width) // 2
        oy = y + header_height + (cell_height - thumbnail.height) // 2
        sheet.paste(thumbnail, (ox, oy))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_file, quality=90)
    return len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("results/visdrone_review")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/visdrone_contact_sheet.jpg")
    )
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    count = build_contact_sheet(
        args.input_dir, args.output, columns=args.columns, limit=args.limit
    )
    print(f"Saved {count}-image contact sheet to {args.output}")


if __name__ == "__main__":
    main()
