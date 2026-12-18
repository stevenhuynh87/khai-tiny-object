"""Check portability of report paths independently of dataset conversion."""

from scripts.convert_visdrone_to_coco import relative_annotation_path


def test_report_path_relative_to_dataset_root(tmp_path) -> None:
    root = tmp_path / "dataset"
    output = root / "coco_final" / "annotations" / "instances_visdrone_train.json"
    assert relative_annotation_path(output, root) == (
        "coco_final/annotations/instances_visdrone_train.json"
    )
