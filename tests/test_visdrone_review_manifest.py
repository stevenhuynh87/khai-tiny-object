"""Verify review metadata for ignored, truncated, and boundary boxes."""

from scripts.visualize_visdrone import review_row


def test_review_row_distinguishes_truncation_and_bounds() -> None:
    image = {"id": 10, "file_name": "test.jpg", "width": 100, "height": 80}
    positives = [
        {"bbox": [0, 20, 20, 10], "truncation": 1},
        {"bbox": [40, 1, 10, 20], "truncation": 0},
        {"bbox": [30, 30, 10, 10], "truncation": 0},
    ]
    ignored = [{"category_id": 0, "score": 0}, {"category_id": 4, "score": 0}]
    row = review_row(3, image, positives, ignored)
    assert row["review_file"] == "review_03.jpg"
    assert row["source_file"] == "test.jpg"
    assert row["valid_boxes"] == 3
    assert row["category_0_regions"] == 1
    assert row["score_zero_foreground"] == 1
    assert row["truncated_positive_boxes"] == 1
    assert row["edge_touching_positive_boxes"] == 1
    assert row["within_2px_of_edge_positive_boxes"] == 2
    assert row["out_of_bounds_positive_boxes"] == 0
