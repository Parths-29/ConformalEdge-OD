"""COCO AP, strict-containment C-mAP, and matched-localization summaries."""

import contextlib
import copy
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.stats import beta

from conformal_edge.calibrator import contains
from conformal_edge.matcher import area, overlaps


def coco_map50(records: list[dict], ground_truth: dict, category_ids: list[int]) -> dict:
    image_ids = [record["image_id"] for record in records]
    wanted = set(image_ids)
    dataset = {
        "info": {},
        "images": [copy.deepcopy(i) for i in ground_truth["images"] if i["id"] in wanted],
        "categories": copy.deepcopy(ground_truth["categories"]),
        "annotations": [],
    }
    for original in ground_truth["annotations"]:
        if original["image_id"] in wanted:
            ann = copy.deepcopy(original)
            ann.setdefault("iscrowd", 0)
            ann.setdefault("area", ann["bbox"][2] * ann["bbox"][3])
            dataset["annotations"].append(ann)
    predictions = []
    for record in records:
        for box, score, category in zip(
            record["boxes"], record["scores"], record["mapped_classes"]
        ):
            if category in category_ids:
                x1, y1, x2, y2 = box
                predictions.append(
                    {
                        "image_id": record["image_id"],
                        "category_id": int(category),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                    }
                )
    if not predictions:
        return {"map50": 0.0, "per_class": {str(c): 0.0 for c in category_ids}}
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = dataset
        truth.createIndex()
        detected = truth.loadRes(predictions)
        evaluator = COCOeval(truth, detected, "bbox")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.params.catIds = sorted(category_ids)
        evaluator.params.iouThrs = np.array([0.5])
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][0, :, :, 0, -1]
    valid = precision[precision >= 0]
    per_class = {}
    for index, category in enumerate(sorted(category_ids)):
        values = precision[:, index]
        values = values[values >= 0]
        per_class[str(category)] = float(values.mean()) if len(values) else None
    return {"map50": float(valid.mean()) if len(valid) else float("nan"), "per_class": per_class}


def interpolated_ap(true_positives, target_count: int) -> float:
    if target_count <= 0:
        return float("nan")
    tp = np.cumsum(np.asarray(true_positives, dtype=float))
    if not len(tp):
        return 0.0
    recall = tp / target_count
    precision = tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(
        np.where(indices < len(precision), precision[np.minimum(indices, len(tp) - 1)], 0).mean()
    )


def conformal_map(
    records: list[dict],
    targets: dict,
    category_ids: list[int],
    iou_threshold: float = 0.5,
    require_containment=True,
) -> float:
    """AP101 with confidence-greedy one-to-one matches satisfying BOTH geometry tests.

    This is C-mAP@IoU=.5,IoA=1 at a given calibration alpha, not alpha used as IoA.
    Limit detections to 100 per image/category to align with COCO maxDets=100.
    """
    class_aps = []
    for category in sorted(category_ids):
        count = sum(
            np.count_nonzero(np.asarray(gt["classes"]) == category) for gt in targets.values()
        )
        if not count:
            continue
        detections = []
        for record in records:
            ids = np.flatnonzero(np.asarray(record["mapped_classes"]) == category)
            ids = ids[np.argsort(-np.asarray(record["scores"])[ids], kind="stable")[:100]]
            for index in ids:
                detections.append((float(record["scores"][index]), record["image_id"], int(index)))
        detections.sort(key=lambda row: -row[0])
        available = {}
        geometry = {}
        by_id = {row["image_id"]: row for row in records}
        for image_id, gt in targets.items():
            gt_ids = np.flatnonzero(np.asarray(gt["classes"]) == category)
            available[image_id] = np.ones(len(gt_ids), dtype=bool)
            iou, ioa = overlaps(by_id[image_id]["boxes"], np.asarray(gt["boxes"])[gt_ids])
            geometry[image_id] = (iou, ioa)
        true_positives = []
        for _, image_id, index in detections:
            iou, ioa = geometry[image_id]
            valid = available[image_id] & (iou[index] >= iou_threshold)
            if require_containment:
                valid &= ioa[index] >= 1 - 1e-9
            candidates = np.flatnonzero(valid)
            matched = bool(len(candidates))
            if matched:
                best = candidates[np.argmax(iou[index, candidates])]
                available[image_id][best] = False
            true_positives.append(matched)
        class_aps.append(interpolated_ap(true_positives, count))
    return float(np.mean(class_aps)) if class_aps else float("nan")


def binomial_interval(successes: int, total: int, confidence: float = 0.95) -> tuple:
    if not total:
        return float("nan"), float("nan")
    tail = (1 - confidence) / 2
    low = 0.0 if not successes else beta.ppf(tail, successes, total - successes + 1)
    high = 1.0 if successes == total else beta.ppf(1 - tail, successes + 1, total - successes)
    return float(low), float(high)


def localization_summary(raw, calibrated, truth, image_ids) -> dict:
    raw, calibrated, truth = map(lambda x: np.asarray(x).reshape(-1, 4), (raw, calibrated, truth))
    covered = contains(calibrated, truth)
    raw_covered = contains(raw, truth)
    inflation = 100 * (area(calibrated) / area(raw) - 1)
    ids = np.asarray(image_ids)
    images_covered = np.array([covered[ids == i].all() for i in np.unique(ids)])
    low, high = binomial_interval(int(images_covered.sum()), len(images_covered))
    return {
        "matched_boxes": len(raw),
        "matched_images": len(images_covered),
        "coverage": float(covered.mean()) if len(raw) else float("nan"),
        "raw_coverage": float(raw_covered.mean()) if len(raw) else float("nan"),
        "image_coverage": float(images_covered.mean()) if len(images_covered) else float("nan"),
        "image_coverage_ci_low": low,
        "image_coverage_ci_high": high,
        "area_inflation_pct": float(inflation.mean()) if len(raw) else float("nan"),
    }
