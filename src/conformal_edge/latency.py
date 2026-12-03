"""Dedicated batch-one timing on an identical, seeded subset for every precision."""

import json
import random
import time

import numpy as np
import pandas as pd

from conformal_edge.data import sha256_file, write_json
from conformal_edge.detector import Detector, decode, preprocess, read_rgb


def _time_one(model, selected, image_root, config):
    detector = Detector(model, config)
    rgb = read_rgb(image_root / selected[0]["file_name"])
    tensor, _ = preprocess(rgb, config["image_size"])
    for _ in range(config["latency_warmup"]):
        detector.session.run(None, {detector.input_name: tensor})
    model_ms, pipeline_ms = [], []
    for image in selected:
        rgb = read_rgb(image_root / image["file_name"])
        start = time.perf_counter()
        tensor, transform = preprocess(rgb, config["image_size"])
        infer_start = time.perf_counter()
        output = detector.session.run(None, {detector.input_name: tensor})[0]
        infer_end = time.perf_counter()
        decode(output, transform, config)
        end = time.perf_counter()
        model_ms.append(1000 * (infer_end - infer_start))
        pipeline_ms.append(1000 * (end - start))
    return model_ms, pipeline_ms


def measure_latency(
    models, test_images, image_root, config, provenance, root, allow_compute=True, force=False
):
    rng = random.Random(config["seed"])
    selected = rng.sample(
        sorted(test_images, key=lambda row: row["id"]), min(100, len(test_images))
    )
    names = sorted(models)
    rng.shuffle(names)
    orders = [names[index:] + names[:index] for index in range(len(names))]
    identity = {
        "model_sha256": {name: sha256_file(models[name]) for name in sorted(models)},
        "annotation_sha256": provenance["annotation_sha256"],
        "image_ids": [row["id"] for row in selected],
        "precision_orders": orders,
        "threads": config["ort_threads"],
        "warmup": config["latency_warmup"],
        "image_size": config["image_size"],
        "postprocessing": {
            key: config[key] for key in ("ap_confidence", "nms_iou", "max_detections")
        },
        "protocol": "shared-100-balanced-positions-v2",
    }
    path = root / "artifacts/latency.json"
    if path.exists() and not force:
        saved = json.loads(path.read_text())
        if saved["identity"] != identity:
            raise ValueError("Dedicated latency identity changed; use --remeasure-latency")
        measurements = saved["measurements"]
        round_summaries = saved["rounds"]
        print("Reusing verified dedicated latency measurements", flush=True)
    else:
        if not allow_compute:
            raise ValueError("Run the full benchmark once to measure dedicated latency")
        accumulated = {name: ([], []) for name in names}
        round_summaries = []
        for round_index, order in enumerate(orders, 1):
            for position, name in enumerate(order, 1):
                print(
                    f"Dedicated latency round {round_index}/{len(orders)}: "
                    f"{name}, {len(selected)} shared images",
                    flush=True,
                )
                model_ms, pipeline_ms = _time_one(models[name], selected, image_root, config)
                accumulated[name][0].extend(model_ms)
                accumulated[name][1].extend(pipeline_ms)
                round_summaries.append(
                    {
                        "round": round_index,
                        "position": position,
                        "precision": name,
                        "samples": len(selected),
                        "inference_p50_ms": float(np.percentile(model_ms, 50)),
                        "inference_p95_ms": float(np.percentile(model_ms, 95)),
                        "pipeline_p50_ms": float(np.percentile(pipeline_ms, 50)),
                        "pipeline_p95_ms": float(np.percentile(pipeline_ms, 95)),
                    }
                )
        measurements = []
        for name in names:
            model_ms, pipeline_ms = accumulated[name]
            measurements.append(
                {
                    "precision": name,
                    "samples": len(model_ms),
                    "unique_images": len(selected),
                    "rounds": len(orders),
                    "batch": 1,
                    "threads": config["ort_threads"],
                    "provider": "CPUExecutionProvider",
                    "inference_p50_ms": float(np.percentile(model_ms, 50)),
                    "inference_p95_ms": float(np.percentile(model_ms, 95)),
                    "pipeline_p50_ms": float(np.percentile(pipeline_ms, 50)),
                    "pipeline_p95_ms": float(np.percentile(pipeline_ms, 95)),
                    "model_measurements_ms": model_ms,
                    "pipeline_measurements_ms": pipeline_ms,
                }
            )
        write_json(
            path, {"identity": identity, "measurements": measurements, "rounds": round_summaries}
        )
    public = [
        {key: value for key, value in row.items() if not key.endswith("measurements_ms")}
        for row in measurements
    ]
    columns = [
        "precision",
        "samples",
        "unique_images",
        "rounds",
        "batch",
        "threads",
        "provider",
        "inference_p50_ms",
        "inference_p95_ms",
        "pipeline_p50_ms",
        "pipeline_p95_ms",
    ]
    pd.DataFrame(public, columns=columns).sort_values("precision").to_csv(
        root / "results/latency.csv", index=False, float_format="%.10g"
    )
    round_columns = [
        "round",
        "position",
        "precision",
        "samples",
        "inference_p50_ms",
        "inference_p95_ms",
        "pipeline_p50_ms",
        "pipeline_p95_ms",
    ]
    pd.DataFrame(round_summaries, columns=round_columns).to_csv(
        root / "results/latency_rounds.csv", index=False, float_format="%.10g"
    )
    return {row["precision"]: row for row in public}
