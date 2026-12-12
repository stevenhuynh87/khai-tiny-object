"""Check the annotated-image QA contact-sheet utility."""

from PIL import Image

from scripts.make_visdrone_contact_sheet import build_contact_sheet


def test_contact_sheet_contains_all_review_images(tmp_path) -> None:
    input_dir = tmp_path / "review"
    input_dir.mkdir()
    for index in range(1, 4):
        Image.new("RGB", (40, 20), "white").save(
            input_dir / f"review_{index:02d}.jpg"
        )
    output = tmp_path / "contact_sheet.jpg"

    count = build_contact_sheet(
        input_dir,
        output,
        columns=2,
        cell_width=100,
        cell_height=80,
    )

    assert count == 3
    with Image.open(output) as sheet:
        assert sheet.size == (200, 212)
