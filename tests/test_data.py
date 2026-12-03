"""Synthetic fixtures test data logic; they are never benchmark observations."""

import copy

import pytest

from conformal_edge.data import (
    assert_split_integrity,
    deduplicate_images,
    resolve_mapping,
    safe_image_path,
    stratified_splits,
    validate_coco,
)


def test_identical_frames_deduplicated_before_splitting(tmp_path):
    for name, content in (("a.jpg", b"same"), ("b.jpg", b"same"), ("c.jpg", b"distinct")):
        (tmp_path / name).write_bytes(content)
    rows = [
        {"id": 8, "file_name": "b.jpg", "period": "night", "weather": "clear"},
        {"id": 1, "file_name": "a.jpg", "period": "daytime", "weather": "clear"},
        {"id": 5, "file_name": "c.jpg", "period": "night", "weather": "rainy"},
    ]
    kept, digests, report = deduplicate_images(rows, tmp_path)
    assert [i["id"] for i in kept] == [1, 5]
    assert digests[1] == digests[8] != digests[5]
    assert report["duplicate_images_excluded"] == 1
    assert report["duplicate_groups_with_conflicting_domains"] == 1
    splits = stratified_splits(kept, {"calibration": 1, "test": 1}, 42)
    assert digests[splits["calibration"][0]] != digests[splits["test"][0]]


def images():
    return [
        {
            "id": i,
            "period": ("day" if i < 2400 else "night"),
            "weather": ("sunny", "cloudy", "rainy")[i % 3],
        }
        for i in range(3000)
    ]


SIZES = {"ptq_calibration": 200, "conformal_calibration": 500, "test": 1500}


def test_exact_sizes_disjoint_reproducible_and_order_independent():
    rows = images()
    splits = stratified_splits(rows, SIZES, 42)
    assert_split_integrity(splits, SIZES)
    assert splits == stratified_splits(list(reversed(rows)), SIZES, 42)
    assert splits != stratified_splits(rows, SIZES, 43)
    assert len(set().union(*map(set, splits.values()))) == 2200
    remaining = {row["id"]: row for row in rows}
    for ids in splits.values():
        for period in ("day", "night"):
            for weather in ("sunny", "cloudy", "rainy"):
                in_stratum = {
                    i
                    for i, row in remaining.items()
                    if (row["period"], row["weather"]) == (period, weather)
                }
                ideal = len(ids) * len(in_stratum) / len(remaining)
                actual = len(in_stratum.intersection(ids))
                assert abs(actual - ideal) < 1
        for i in ids:
            del remaining[i]


def test_overlap_and_insufficient_data_rejected():
    with pytest.raises(ValueError, match="overlap"):
        assert_split_integrity({"a": [1], "b": [1]}, {"a": 1, "b": 1})
    with pytest.raises(ValueError, match="Not enough"):
        stratified_splits(images()[:10], SIZES, 42)


@pytest.mark.parametrize("filename", ["../escape.jpg", "C:/escape.jpg", "..\\escape.jpg"])
def test_unsafe_image_paths_rejected(tmp_path, filename):
    with pytest.raises(ValueError):
        safe_image_path(tmp_path, filename)


def test_mapping_resolves_actual_ids():
    mapping = resolve_mapping(
        [{"name": "pedestrian", "id": 917}],
        {
            "common_names": ["pedestrian", "tram"],
            "class_map": {
                "person": {"coco_category_id": 1, "yolo_class_index": 0, "coda_name": "pedestrian"}
            },
        },
    )
    assert mapping[0]["coda_category_id"] == 917


def test_missing_semantics_rejected():
    with pytest.raises(ValueError, match="mapped category"):
        resolve_mapping(
            [{"name": "car", "id": 5}],
            {"common_names": ["pedestrian"], "class_map": {"person": {"coda_name": "pedestrian"}}},
        )


def test_validate_file_tags_and_annotation_integrity(tmp_path):
    (tmp_path / "sample.jpg").write_bytes(b"synthetic validation fixture, not real data")
    data = {
        "images": [
            {
                "id": 1,
                "file_name": "sample.jpg",
                "width": 10,
                "height": 10,
                "period": "daytime",
                "weather": "clear",
            }
        ],
        "categories": [{"id": 9, "name": "car"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 9, "bbox": [1, 1, 2, 3]}],
    }
    validate_coco(data, tmp_path, 1)
    for field, value in (("period", "unknown"), ("weather", None), ("file_name", "absent.jpg")):
        invalid = copy.deepcopy(data)
        invalid["images"][0][field] = value
        with pytest.raises(ValueError):
            validate_coco(invalid, tmp_path, 1)
    data["annotations"][0]["category_id"] = 100
    with pytest.raises(ValueError, match="unknown image or category"):
        validate_coco(data, tmp_path, 1)
