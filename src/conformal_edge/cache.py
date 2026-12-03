"""Parquet prediction cache and provenance; downstream statistics never call inference."""

import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from conformal_edge.data import sha256_file, write_json
from conformal_edge.detector import Detector, decode, preprocess, read_rgb

SCHEMA = pa.schema(
    [
        ("image_id", pa.int64()),
        ("split", pa.string()),
        ("boxes", pa.list_(pa.list_(pa.float64(), 4))),
        ("scores", pa.list_(pa.float32())),
        ("classes", pa.list_(pa.int16())),
        ("inference_ms", pa.float64()),
        ("pipeline_ms", pa.float64()),
    ]
)


def cache_predictions(
    model: Path,
    name: str,
    selected_images: list,
    split_by_id: dict,
    image_root: Path,
    directory: Path,
    config: dict,
    provenance: dict,
):
    directory.mkdir(parents=True, exist_ok=True)
    path, meta_path = directory / f"{name}.parquet", directory / f"{name}.json"
    identity = {
        "model_sha256": sha256_file(model),
        "image_ids": sorted(split_by_id),
        "annotation_sha256": provenance["annotation_sha256"],
        "config": config,
        "cache_schema": 1,
    }
    if path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text())
        if metadata["identity"] == identity:
            if sha256_file(path) != metadata["parquet_sha256"]:
                raise ValueError(f"Prediction cache checksum mismatch: {name}")
            print(f"Reusing verified {name} prediction cache", flush=True)
            return pq.read_table(path).to_pylist(), metadata
        raise ValueError(f"Stale {name} cache; delete it or use a new artifacts directory")
    detector = Detector(model, config)
    first = read_rgb(image_root / selected_images[0]["file_name"])
    tensor, _ = preprocess(first, config["image_size"])
    for _ in range(config["latency_warmup"]):
        detector.session.run(None, {detector.input_name: tensor})
    records = []
    started = time.perf_counter()
    for number, image in enumerate(selected_images, 1):
        rgb = read_rgb(image_root / image["file_name"])
        if rgb.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"Decoded image dimensions disagree with annotations: {image['id']}")
        t0 = time.perf_counter()
        tensor, transform = preprocess(rgb, config["image_size"])
        t1 = time.perf_counter()
        output = detector.session.run(None, {detector.input_name: tensor})[0]
        t2 = time.perf_counter()
        boxes, scores, classes = decode(output, transform, config)
        t3 = time.perf_counter()
        records.append(
            {
                "image_id": image["id"],
                "split": split_by_id[image["id"]],
                "boxes": boxes.tolist(),
                "scores": scores.tolist(),
                "classes": classes.tolist(),
                "inference_ms": 1000 * (t2 - t1),
                "pipeline_ms": 1000 * (t3 - t0),
            }
        )
        if number % 100 == 0 or number == len(selected_images):
            print(
                f"{name}: {number}/{len(selected_images)}, "
                f"elapsed {time.perf_counter() - started:.1f}s",
                flush=True,
            )
            # Partial files are never treated as completed caches.
            pq.write_table(
                pa.Table.from_pylist(records, schema=SCHEMA),
                path.with_suffix(".partial.parquet"),
                compression="zstd",
            )
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), path, compression="zstd")
    path.with_suffix(".partial.parquet").unlink(missing_ok=True)
    test = [record for record in records if record["split"] == "test"]
    metadata = {
        "identity": identity,
        "rows": len(records),
        "test_latency_samples": len(test),
        "warmup": config["latency_warmup"],
        "batch": 1,
        "execution_provider": "CPUExecutionProvider",
        "threads": config["ort_threads"],
        "inference_p50_ms": float(np.percentile([r["inference_ms"] for r in test], 50)),
        "inference_p95_ms": float(np.percentile([r["inference_ms"] for r in test], 95)),
        "pipeline_p50_ms": float(np.percentile([r["pipeline_ms"] for r in test], 50)),
        "pipeline_p95_ms": float(np.percentile([r["pipeline_ms"] for r in test], 95)),
        "timing_scope": (
            "Pipeline = letterbox + model + decode/NMS; excludes disk I/O and RGB decode"
        ),
        "parquet_sha256": sha256_file(path),
    }
    write_json(meta_path, metadata)
    # Roundtrip the same schema used by all cache-only reruns.
    return pq.read_table(path).to_pylist(), metadata
