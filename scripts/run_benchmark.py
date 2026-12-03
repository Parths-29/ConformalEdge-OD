"""Regenerate measured exports, prediction caches, tables, figures and README results."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLBACKEND", "Agg")

import yaml

from conformal_edge.cache import cache_predictions
from conformal_edge.data import assert_split_integrity, sha256_file, write_json
from conformal_edge.metrics import coco_map50
from conformal_edge.quantize import export_fp16, export_fp32, export_int8, inspect_execution

ROOT = Path(__file__).resolve().parents[1]


def load_data(root=ROOT):
    config = yaml.safe_load((root / "configs/coda_eval.yaml").read_text())
    prepared = root / "data/coda/prepared"
    provenance = json.loads((prepared / "provenance.json").read_text())
    manifests = json.loads((prepared / "splits.json").read_text())
    splits = manifests["splits"]
    assert_split_integrity(splits, config["split_sizes"])
    if manifests["seed"] != config["seed"]:
        raise ValueError("Config seed differs from prepared splits; rerun preparation")
    annotations = Path(provenance["annotations"])
    if sha256_file(annotations) != provenance["annotation_sha256"]:
        raise ValueError("Annotation contents changed since preparation")
    data = json.loads(annotations.read_text())
    mapping = json.loads((prepared / "class_mapping.json").read_text())
    return config, provenance, splits, data, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "models", "cache", "evaluate"], default="all")
    parser.add_argument(
        "--exclude-detect-head",
        action="store_true",
        help="Also measure the explicitly excluded Detect-head INT8 variant",
    )
    parser.add_argument(
        "--remeasure-latency",
        action="store_true",
        help="Remeasure the dedicated shared-image CPU latency pass",
    )
    args = parser.parse_args()
    config, provenance, splits, truth, mapping = load_data()
    if config["model"] != "yolov8n":
        raise ValueError("This benchmark implements YOLOv8n; refuse a silent model substitution")
    directory = ROOT / "artifacts/models"
    directory.mkdir(parents=True, exist_ok=True)
    config_fingerprint = {
        "image_size": config["image_size"],
        "opset": config["opset"],
        "ptq_ids": splits["ptq_calibration"],
        "annotation_sha256": provenance["annotation_sha256"],
    }
    fingerprint_file = directory / "export_identity.json"
    if fingerprint_file.exists() and json.loads(fingerprint_file.read_text()) != config_fingerprint:
        raise ValueError("Model export identity changed; use a clean artifacts directory")
    write_json(fingerprint_file, config_fingerprint)
    by_id = {image["id"]: image for image in truth["images"]}
    image_root = Path(provenance["images"])
    ptq_paths = [image_root / by_id[i]["file_name"] for i in splits["ptq_calibration"]]
    if args.stage != "evaluate":
        print("Exporting/verifying FP32, FP16 and static INT8 graphs", flush=True)
        fp32 = export_fp32(directory, config)
        models = {
            "fp32": fp32,
            "fp16": export_fp16(fp32, directory),
            "int8": export_int8(fp32, directory, ptq_paths, config),
        }
        if (directory / "yolov8n_int8_head_excluded.onnx").exists():
            models["int8_head_excluded"] = directory / "yolov8n_int8_head_excluded.onnx"
        if args.exclude_detect_head:
            models["int8_head_excluded"] = export_int8(fp32, directory, ptq_paths, config, True)
        graph_report = {}
        for name, path in models.items():
            graph_report[name] = inspect_execution(path, directory, config)
            print(f"{name}: {path.name}, {path.stat().st_size} bytes, CPU session OK", flush=True)
        write_json(ROOT / "results/model_graphs.json", graph_report)
        if args.stage == "models":
            return 0
    else:
        models = {name: directory / f"yolov8n_{name}.onnx" for name in ("fp32", "fp16", "int8")}
        if (directory / "yolov8n_int8_head_excluded.onnx").exists():
            models["int8_head_excluded"] = directory / "yolov8n_int8_head_excluded.onnx"
    split_by_id = {i: name for name in ("conformal_calibration", "test") for i in splits[name]}
    selected = [by_id[i] for name in ("conformal_calibration", "test") for i in splits[name]]
    caches, cache_meta = {}, {}
    for name, model in models.items():
        if args.stage == "evaluate":
            import pyarrow.parquet as pq

            cache_path = ROOT / f"artifacts/predictions/{name}.parquet"
            meta = json.loads(cache_path.with_suffix(".json").read_text())
            if meta["identity"]["config"] != config:
                raise ValueError("Cache config changed; regenerate predictions")
            if meta["identity"]["annotation_sha256"] != provenance["annotation_sha256"]:
                raise ValueError("Cache annotation identity changed; regenerate predictions")
            if meta["identity"]["image_ids"] != sorted(split_by_id):
                raise ValueError("Cache split membership changed; regenerate predictions")
            if model.exists() and meta["identity"]["model_sha256"] != sha256_file(model):
                raise ValueError("Cache model identity changed; regenerate predictions")
            if sha256_file(cache_path) != meta["parquet_sha256"]:
                raise ValueError("Prediction cache checksum mismatch")
            caches[name], cache_meta[name] = pq.read_table(cache_path).to_pylist(), meta
        else:
            caches[name], cache_meta[name] = cache_predictions(
                model,
                name,
                selected,
                split_by_id,
                image_root,
                ROOT / "artifacts/predictions",
                config,
                provenance,
            )
    yolo_to_coda = {row["yolo_class_index"]: row["coda_category_id"] for row in mapping}
    category_ids = sorted(yolo_to_coda.values())
    for records in caches.values():
        for row in records:
            row["mapped_classes"] = [yolo_to_coda.get(c, -1) for c in row["classes"]]
    raw_ap = {
        name: coco_map50([r for r in records if r["split"] == "test"], truth, category_ids)
        for name, records in caches.items()
    }
    # The requested threshold triggers a separately reported diagnostic, never test-set tuning.
    if (
        raw_ap["fp32"]["map50"] - raw_ap["int8"]["map50"] > 0.10
        and "int8_head_excluded" not in caches
        and args.stage != "evaluate"
    ):
        print("INT8 lost >10 mAP points: measuring Detect-head exclusion diagnostic", flush=True)
        model = export_int8(models["fp32"], directory, ptq_paths, config, True)
        name = "int8_head_excluded"
        models[name] = model
        caches[name], cache_meta[name] = cache_predictions(
            model,
            name,
            selected,
            split_by_id,
            image_root,
            ROOT / "artifacts/predictions",
            config,
            provenance,
        )
        for row in caches[name]:
            row["mapped_classes"] = [yolo_to_coda.get(c, -1) for c in row["classes"]]
        raw_ap[name] = coco_map50(
            [r for r in caches[name] if r["split"] == "test"], truth, category_ids
        )
        graph_report[name] = inspect_execution(model, directory, config)
        write_json(ROOT / "results/model_graphs.json", graph_report)
    write_json(ROOT / "results/raw_map.json", raw_ap)
    print("Raw common-class mAP@0.5: " + json.dumps(raw_ap), flush=True)
    if args.stage == "cache":
        return 0
    from conformal_edge.latency import measure_latency

    latency = measure_latency(
        models,
        [by_id[i] for i in splits["test"]],
        image_root,
        config,
        provenance,
        ROOT,
        allow_compute=args.stage != "evaluate",
        force=args.remeasure_latency,
    )
    for name, measured in latency.items():
        for key in ("inference_p50_ms", "inference_p95_ms", "pipeline_p50_ms", "pipeline_p95_ms"):
            cache_meta[name][key] = measured[key]
    environment = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_brand": __import__("cpuinfo").get_cpu_info().get("brand_raw", "unknown"),
        "python": platform.python_version(),
        "provider": "CPUExecutionProvider",
        "threads": config["ort_threads"],
        "batch": 1,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "scipy",
                "torch",
                "ultralytics",
                "onnx",
                "onnxruntime",
                "onnxconverter-common",
                "pandas",
                "pyarrow",
                "gradio",
                "puncc",
            )
        },
        "annotation_sha256": provenance["annotation_sha256"],
        "split_manifest_sha256": sha256_file(ROOT / "data/coda/prepared/splits.json"),
        "config_sha256": sha256_file(ROOT / "configs/coda_eval.yaml"),
        "note": "CPU-only comparison; GPU detected separately but no GPU latency claim",
    }
    try:
        environment["gpu_inventory"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        environment["gpu_inventory"] = "Not available"
    if (directory / "weights.json").exists():
        environment["pretrained_weights"] = json.loads((directory / "weights.json").read_text())
    write_json(ROOT / "results/environment.json", environment)
    from conformal_edge.evaluation import evaluate_all
    from conformal_edge.reporting import build_report

    tables = evaluate_all(caches, cache_meta, raw_ap, truth, mapping, config, ROOT)
    build_report(tables, config, ROOT)
    print(
        "BENCHMARK COMPLETE: measured CSVs, figures, calibration and README regenerated.",
        flush=True,
    )
    print(tables["summary"].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
