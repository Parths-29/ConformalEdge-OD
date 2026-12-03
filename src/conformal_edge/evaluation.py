"""All conformal statistics and ablations are computed from cached predictions."""

from collections import defaultdict

import numpy as np
import pandas as pd

from conformal_edge.calibrator import BoxCalibrator
from conformal_edge.data import write_json
from conformal_edge.matcher import match_boxes
from conformal_edge.metrics import conformal_map, localization_summary


def targets_for(records, truth):
    annotations = defaultdict(list)
    for ann in truth["annotations"]:
        if not ann.get("iscrowd", 0):
            annotations[ann["image_id"]].append(ann)
    targets = {}
    for record in records:
        boxes, classes = [], []
        for ann in annotations[record["image_id"]]:
            x, y, width, height = ann["bbox"]
            boxes.append([x, y, x + width, y + height])
            classes.append(ann["category_id"])
        targets[record["image_id"]] = {
            "boxes": np.asarray(boxes, dtype=float).reshape(-1, 4),
            "classes": np.asarray(classes, dtype=int),
        }
    return targets


def matched_arrays(records, targets, image_metadata, category_ids, config):
    predictions, truth_boxes, image_ids, periods, weather, classes = [], [], [], [], [], []
    ground_truth_count = 0
    for record in records:
        gt = targets[record["image_id"]]
        p_mask = (np.asarray(record["scores"]) >= config["detection_confidence"]) & np.isin(
            record["mapped_classes"], category_ids
        )
        g_mask = np.isin(gt["classes"], category_ids)
        p = np.asarray(record["boxes"]).reshape(-1, 4)[p_mask]
        p_classes = np.asarray(record["mapped_classes"])[p_mask]
        g, g_classes = gt["boxes"][g_mask], gt["classes"][g_mask]
        ground_truth_count += len(g)
        pairs = match_boxes(p, g, p_classes, g_classes, config["match_iou"])
        metadata = image_metadata[record["image_id"]]
        for pi, gi in pairs:
            predictions.append(p[pi])
            truth_boxes.append(g[gi])
            image_ids.append(record["image_id"])
            periods.append(metadata["period"])
            weather.append(metadata["weather"])
            classes.append(g_classes[gi])
    return {
        "predictions": np.asarray(predictions).reshape(-1, 4),
        "targets": np.asarray(truth_boxes).reshape(-1, 4),
        "image_ids": np.asarray(image_ids),
        "period": np.asarray(periods),
        "weather": np.asarray(weather),
        "classes": np.asarray(classes),
        "common_gt_count": ground_truth_count,
    }


def miss_table(records, targets, image_metadata, categories, category_ids, config):
    names = {c["id"]: c["name"] for c in categories}
    rows = []
    for record in records:
        gt = targets[record["image_id"]]
        keep = np.asarray(record["scores"]) >= config["detection_confidence"]
        p = np.asarray(record["boxes"]).reshape(-1, 4)[keep]
        pairs = match_boxes(p, gt["boxes"], threshold=config["match_iou"])
        found = set(pairs[:, 1].tolist())
        metadata = image_metadata[record["image_id"]]
        for category in np.unique(gt["classes"]):
            ids = np.flatnonzero(gt["classes"] == category)
            name = names[category]
            group = (
                "mapped_common"
                if category in category_ids
                else "unmapped_common"
                if name in config["common_names"]
                else "novel"
            )
            rows.append(
                {
                    "image_id": record["image_id"],
                    "category_id": int(category),
                    "category": name,
                    "group": group,
                    "period": metadata["period"],
                    "weather": metadata["weather"],
                    "gt_count": len(ids),
                    "miss_count": sum(index not in found for index in ids),
                }
            )
    return pd.DataFrame(rows)


def rate(frame, group):
    part = frame[frame["group"] == group]
    denominator = int(part["gt_count"].sum())
    return float(part["miss_count"].sum() / denominator) if denominator else float("nan")


def conformal_records(records, calibrator, alpha):
    return [{**row, "boxes": calibrator.predict(row["boxes"], alpha).tolist()} for row in records]


def evaluate_all(caches, cache_meta, raw_ap, truth, mapping, config, root):
    image_metadata = {image["id"]: image for image in truth["images"]}
    category_ids = sorted(row["coda_category_id"] for row in mapping)
    output = root / "results"
    output.mkdir(exist_ok=True)
    conformal_rows, slice_rows, summary_rows, ap_rows, miss_rows, ablation_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    calibration_export = {"unit": config["calibration_unit"], "models": {}}
    calibrators, tests, testing_records, all_targets, misses = {}, {}, {}, {}, {}
    for precision, records in caches.items():
        test_records = [row for row in records if row["split"] == "test"]
        cal_records = [row for row in records if row["split"] == "conformal_calibration"]
        test_targets, cal_targets = (
            targets_for(test_records, truth),
            targets_for(cal_records, truth),
        )
        matched_test = matched_arrays(
            test_records, test_targets, image_metadata, category_ids, config
        )
        matched_cal = matched_arrays(cal_records, cal_targets, image_metadata, category_ids, config)
        tests[precision], testing_records[precision], all_targets[precision] = (
            matched_test,
            test_records,
            test_targets,
        )
        miss = miss_table(
            test_records, test_targets, image_metadata, truth["categories"], category_ids, config
        )
        misses[precision] = miss
        miss_rows.append(miss.assign(precision=precision))
        calibration_export["models"][precision] = {}
        raw_cmap = conformal_map(test_records, test_targets, category_ids)
        for category, value in raw_ap[precision]["per_class"].items():
            ap_rows.append({"precision": precision, "category_id": int(category), "ap50": value})
        for method in ("additive", "multiplicative"):
            calibrator = BoxCalibrator(method, config["calibration_unit"]).fit(
                matched_cal["predictions"], matched_cal["targets"], matched_cal["image_ids"]
            )
            calibrators[(precision, method)] = calibrator
            calibration_export["models"][precision][method] = {
                "scores": sorted(calibrator.scores.tolist()),
                "matched_boxes": len(matched_cal["targets"]),
                "calibration_units": len(calibrator.scores),
                "quantiles": {str(a): calibrator.quantile(a) for a in config["alpha_grid"]},
            }
            for alpha in config["alpha_grid"]:
                adjusted = calibrator.predict(matched_test["predictions"], alpha)
                values = localization_summary(
                    matched_test["predictions"],
                    adjusted,
                    matched_test["targets"],
                    matched_test["image_ids"],
                )
                calibrated_predictions = conformal_records(test_records, calibrator, alpha)
                cmap = conformal_map(calibrated_predictions, test_targets, category_ids)
                common_gt = matched_test["common_gt_count"]
                row = {
                    "precision": precision,
                    "method": method,
                    "alpha": alpha,
                    "target_coverage": 1 - alpha,
                    "margin": calibrator.quantile(alpha),
                    "calibration_units": len(calibrator.scores),
                    **values,
                    "cmap50": cmap,
                    "raw_cmap50": raw_cmap,
                    "map50": raw_ap[precision]["map50"],
                    "common_gt_count": common_gt,
                    "common_class_aware_miss_rate": 1 - len(matched_test["targets"]) / common_gt,
                    "novel_miss_rate": rate(miss, "novel"),
                    "unmapped_common_miss_rate": rate(miss, "unmapped_common"),
                }
                conformal_rows.append(row)
                for axis, labels in (
                    ("period", config["period_values"]),
                    ("weather", config["weather_values"]),
                ):
                    for label in labels:
                        mask = matched_test[axis] == label
                        stats = localization_summary(
                            matched_test["predictions"][mask],
                            adjusted[mask],
                            matched_test["targets"][mask],
                            matched_test["image_ids"][mask],
                        )
                        miss_slice = miss[miss[axis] == label]
                        slice_rows.append(
                            {
                                "precision": precision,
                                "method": method,
                                "alpha": alpha,
                                "axis": axis,
                                "slice": label,
                                **stats,
                                "novel_miss_rate": rate(miss_slice, "novel"),
                            }
                        )
                for label in ("clear", "adverse", "overcast"):
                    labels = config["slice_groups"][label]
                    mask = np.isin(matched_test["weather"], labels)
                    stats = localization_summary(
                        matched_test["predictions"][mask],
                        adjusted[mask],
                        matched_test["targets"][mask],
                        matched_test["image_ids"][mask],
                    )
                    slice_rows.append(
                        {
                            "precision": precision,
                            "method": method,
                            "alpha": alpha,
                            "axis": "weather_group",
                            "slice": label,
                            **stats,
                            "novel_miss_rate": rate(miss[miss.weather.isin(labels)], "novel"),
                        }
                    )
                if alpha == 0.1 and method == "additive":
                    summary_rows.append(
                        {
                            "model": "YOLOv8n",
                            "precision": precision,
                            "inference_p50_ms": cache_meta[precision]["inference_p50_ms"],
                            "inference_p95_ms": cache_meta[precision]["inference_p95_ms"],
                            "pipeline_p50_ms": cache_meta[precision]["pipeline_p50_ms"],
                            "pipeline_p95_ms": cache_meta[precision]["pipeline_p95_ms"],
                            **{
                                key: row[key]
                                for key in (
                                    "map50",
                                    "cmap50",
                                    "coverage",
                                    "image_coverage",
                                    "area_inflation_pct",
                                    "novel_miss_rate",
                                    "common_class_aware_miss_rate",
                                )
                            },
                            "coverage_day": next(
                                s["coverage"]
                                for s in reversed(slice_rows)
                                if s["precision"] == precision and s["slice"] == "daytime"
                            ),
                            "coverage_night": next(
                                s["coverage"]
                                for s in reversed(slice_rows)
                                if s["precision"] == precision and s["slice"] == "night"
                            ),
                        }
                    )
        print(
            f"Evaluated {precision}: {len(matched_test['targets'])} test TPs, "
            f"{len(matched_cal['targets'])} calibration TPs",
            flush=True,
        )
    # Fair comparison: apply both FP32 and INT8 margins to the exact same INT8 test matches.
    extra_rows = []
    for precision in caches:
        if not precision.startswith("int8"):
            continue
        matched = tests[precision]
        for method in ("additive", "multiplicative"):
            for alpha in config["alpha_grid"]:
                for source in ("fp32", precision):
                    cal = calibrators[(source, method)]
                    adjusted = cal.predict(matched["predictions"], alpha)
                    stats = localization_summary(
                        matched["predictions"], adjusted, matched["targets"], matched["image_ids"]
                    )
                    ablation_rows.append(
                        {
                            "precision": precision,
                            "calibration_source": source,
                            "method": method,
                            "alpha": alpha,
                            "margin": cal.quantile(alpha),
                            **stats,
                        }
                    )
            fp = next(
                r
                for r in conformal_rows
                if r["precision"] == "fp32" and r["method"] == method and r["alpha"] == 0.1
            )
            quantized = next(
                r
                for r in conformal_rows
                if r["precision"] == precision and r["method"] == method and r["alpha"] == 0.1
            )
            transferred = next(
                r
                for r in ablation_rows
                if r["precision"] == precision
                and r["calibration_source"] == "fp32"
                and r["method"] == method
                and r["alpha"] == 0.1
            )
            extra_rows.append(
                {
                    "precision": precision,
                    "method": method,
                    "alpha": 0.1,
                    "fp32_margin": fp["margin"],
                    "int8_margin": quantized["margin"],
                    "margin_delta": quantized["margin"] - fp["margin"],
                    "fp32_own_area_inflation_pct": fp["area_inflation_pct"],
                    "int8_own_area_inflation_pct": quantized["area_inflation_pct"],
                    "own_area_delta_percentage_points": quantized["area_inflation_pct"]
                    - fp["area_inflation_pct"],
                    "same_int8_boxes_extra_area_percentage_points": quantized["area_inflation_pct"]
                    - transferred["area_inflation_pct"],
                    "transfer_coverage": transferred["coverage"],
                    "recalibrated_coverage": quantized["coverage"],
                }
            )
    tables = {
        "summary": pd.DataFrame(summary_rows),
        "conformal": pd.DataFrame(conformal_rows),
        "slices": pd.DataFrame(slice_rows),
        "ap_per_class": pd.DataFrame(ap_rows),
        "misses": pd.concat(miss_rows, ignore_index=True)
        .groupby(
            ["precision", "category_id", "category", "group", "period", "weather"],
            as_index=False,
        )[["gt_count", "miss_count"]]
        .sum(),
        "transfer_ablation": pd.DataFrame(ablation_rows),
        "extra_inflation": pd.DataFrame(extra_rows),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.10g")
    write_json(output / "calibration.json", calibration_export)
    return tables
