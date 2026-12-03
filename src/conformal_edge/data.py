"""Strict CODA validation and deterministic, joint-domain stratified splitting."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_image_path(root: Path, filename: str) -> Path:
    # Resolve both slash conventions so Windows paths cannot evade checks on Linux.
    normalized = filename.replace("\\", "/")
    if ":" in normalized or normalized.startswith("/"):
        raise ValueError(f"Absolute image filename: {filename}")
    path = (root / normalized).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image filename escapes image directory: {filename}")
    return path


def validate_coco(
    data: dict,
    image_root: Path,
    expected_images: int,
    period_values: tuple = ("daytime", "night", "dawn&dusk"),
    weather_values: tuple = ("clear", "overcast", "rainy", "snowy"),
) -> None:
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list) or not data[key]:
            raise ValueError(f"Missing or empty COCO list: {key}")
    images = data["images"]
    if len(images) != expected_images:
        raise ValueError(f"Expected {expected_images} validation images, found {len(images)}")
    image_ids = [image["id"] for image in images]
    names = [image["file_name"].replace("\\", "/") for image in images]
    if len(set(image_ids)) != len(images) or len(set(names)) != len(images):
        raise ValueError("Duplicate image IDs or filenames")
    categories = data["categories"]
    category_ids = {category["id"] for category in categories}
    category_names = {category["name"].casefold() for category in categories}
    if len(category_ids) != len(categories) or len(category_names) != len(categories):
        raise ValueError("Duplicate category IDs or names")
    image_by_id = {image["id"]: image for image in images}
    resolved_paths = set()
    for image in images:
        if image.get("period") not in period_values:
            raise ValueError(f"Missing or unknown period on image {image['id']}")
        if image.get("weather") not in weather_values:
            raise ValueError(f"Missing or unknown weather on image {image['id']}")
        if not all(math.isfinite(image[k]) and image[k] > 0 for k in ("width", "height")):
            raise ValueError(f"Invalid dimensions on image {image['id']}")
        path = safe_image_path(image_root, image["file_name"])
        if path in resolved_paths:
            raise ValueError("Two image entries resolve to the same file")
        resolved_paths.add(path)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty image: {path}")
    annotation_ids = set()
    for ann in data["annotations"]:
        if ann["id"] in annotation_ids:
            raise ValueError("Duplicate annotation ID")
        annotation_ids.add(ann["id"])
        if ann["image_id"] not in image_by_id or ann["category_id"] not in category_ids:
            raise ValueError("Annotation references unknown image or category")
        bbox = ann.get("bbox", [])
        if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
            raise ValueError("Invalid bounding box")
        if bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError("Nonpositive bounding box dimensions")


def stratified_splits(images: list[dict], sizes: dict[str, int], seed: int) -> dict:
    """Sample without replacement using largest-remainder joint-stratum allocation.

    Each split approximates the remaining pool's period/weather proportions.
    Rounded counts are exact; rare strata may receive zero in a small split.
    """
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes.values()):
        raise ValueError("Split sizes must be positive integers")
    if sum(sizes.values()) > len(images):
        raise ValueError("Not enough images for requested disjoint splits")
    ids = [image["id"] for image in images]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs")
    rng = random.Random(seed)
    pools = defaultdict(list)
    for image in sorted(images, key=lambda row: row["id"]):
        pools[(image["period"], image["weather"])].append(image["id"])
    for key in sorted(pools):
        rng.shuffle(pools[key])
    result = {}
    for split, size in sizes.items():
        total = sum(map(len, pools.values()))
        # Integer arithmetic gives exact, deterministic largest remainders.
        counts = {key: size * len(pool) // total for key, pool in pools.items()}
        priority = sorted(pools, key=lambda key: (-(size * len(pools[key]) % total), key))
        for key in priority[: size - sum(counts.values())]:
            counts[key] += 1
        selected = []
        for key in sorted(pools):
            count = counts[key]
            selected.extend(pools[key][:count])
            del pools[key][:count]
        result[split] = sorted(selected)
    assert_split_integrity(result, sizes)
    return result


def deduplicate_images(images: list[dict], image_root: Path) -> tuple[list[dict], dict, dict]:
    """Keep the lowest ID per byte-identical frame before any split is selected."""
    groups = defaultdict(list)
    digests = {}
    for image in sorted(images, key=lambda row: row["id"]):
        digest = sha256_file(safe_image_path(image_root, image["file_name"]))
        groups[digest].append(image)
        digests[image["id"]] = digest
    kept = sorted((group[0] for group in groups.values()), key=lambda row: row["id"])
    duplicates = [group for group in groups.values() if len(group) > 1]
    summary = {
        "unique_images": len(kept),
        "duplicate_images_excluded": len(images) - len(kept),
        "duplicate_groups": len(duplicates),
        "duplicate_groups_with_conflicting_domains": sum(
            len({(i["period"], i["weather"]) for i in group}) > 1 for group in duplicates
        ),
        "policy": "lowest image ID per SHA-256 before stratification",
    }
    return kept, digests, summary


def assert_split_integrity(splits: dict, sizes: dict) -> None:
    if set(splits) != set(sizes):
        raise ValueError("Unexpected split names")
    seen = set()
    for name, ids in splits.items():
        if len(ids) != sizes[name] or len(ids) != len(set(ids)):
            raise ValueError(f"Wrong size or duplicate IDs in {name}")
        if seen.intersection(ids):
            raise ValueError(f"Split overlap detected in {name}")
        seen.update(ids)


def resolve_mapping(categories: list[dict], config: dict) -> list[dict]:
    by_name = {category["name"].casefold(): category for category in categories}
    required = {entry["coda_name"] for entry in config["class_map"].values()}
    if not required.issubset(config["common_names"]):
        raise ValueError("Mapped targets must be configured common categories")
    missing = required - set(by_name)
    if missing:
        raise ValueError(f"Expected mapped category names absent: {sorted(missing)}")
    rows = []
    for coco_name, entry in config["class_map"].items():
        target = by_name[entry["coda_name"].casefold()]
        rows.append({"coco_name": coco_name, **entry, "coda_category_id": target["id"]})
    return rows


def domain_counts(images: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(f"{i['period']}/{i['weather']}" for i in images).items()))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
