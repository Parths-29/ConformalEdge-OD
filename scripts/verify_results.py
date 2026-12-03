"""Validate published results against their CSVs and calibration artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from conformal_edge.calibrator import finite_quantile

ROOT = Path(__file__).resolve().parents[1]


def main():
    result = ROOT / "results"
    config = yaml.safe_load((ROOT / "configs/coda_eval.yaml").read_text())
    summary = pd.read_csv(result / "summary.csv")
    conformal = pd.read_csv(result / "conformal.csv")
    latency = pd.read_csv(result / "latency.csv")
    calibration = json.loads((result / "calibration.json").read_text())
    assert {"fp32", "fp16", "int8"}.issubset(summary.precision)
    for filename in ("README.md", "docs/results.md"):
        text = (ROOT / filename).read_text(encoding="utf-8")
        for row in summary.itertuples():
            line = next(
                line
                for line in text.splitlines()
                if line.startswith(f"| {row.model} / {row.precision.upper()} |")
            )
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            actual = [float(part.strip()) for cell in cells[1:] for part in cell.split("/")]
            expected = [
                row.inference_p50_ms,
                row.inference_p95_ms,
                100 * row.map50,
                100 * row.cmap50,
                100 * row.coverage_day,
                100 * row.coverage_night,
                row.area_inflation_pct,
                100 * row.novel_miss_rate,
            ]
            assert actual == [float(f"{value:.2f}") for value in expected], filename
    for row in summary.itertuples():
        timing = latency[latency.precision == row.precision].iloc[0]
        assert timing.samples == 100 * len(summary) and timing.batch == 1
        assert timing.inference_p95_ms >= timing.inference_p50_ms > 0
        assert timing.pipeline_p50_ms >= timing.inference_p50_ms
        assert timing.pipeline_p95_ms >= timing.inference_p95_ms
        assert np.isclose(row.inference_p50_ms, timing.inference_p50_ms, rtol=1e-8)
    for (precision, method), part in conformal.groupby(["precision", "method"]):
        part = part.sort_values("alpha")
        assert part.alpha.tolist() == config["alpha_grid"]
        assert (
            np.isfinite(part[["coverage", "image_coverage", "area_inflation_pct", "cmap50"]])
            .all()
            .all()
        )
        assert part.coverage.between(0, 1).all() and part.cmap50.between(0, 1).all()
        assert np.all(np.diff(part.coverage) <= 1e-9)
        assert np.all(np.diff(part.area_inflation_pct) <= 1e-7)
        scores = calibration["models"][precision][method]["scores"]
        for row in part.itertuples():
            assert np.isclose(row.margin, finite_quantile(scores, row.alpha), rtol=1e-8)
            assert np.isclose(
                row.common_class_aware_miss_rate,
                1 - row.matched_boxes / row.common_gt_count,
                rtol=1e-8,
            )
    data = json.loads((result / "phase1_data_report.json").read_text())
    assert (
        data["id_overlap"] == data["filename_overlap"] == data["cross_split_content_overlap"] == 0
    )
    assert {k: v["size"] for k, v in data["splits"].items()} == config["split_sizes"]
    assert "image_id" not in pd.read_csv(result / "misses.csv").columns
    for name in ("coverage", "transfer_inflation", "domain_drift"):
        with Image.open(result / f"figures/{name}.png") as image:
            assert image.width >= 1000 and image.height >= 400
            image.verify()
    print("PASS: README and results tables exactly match CSVs after stated rounding.")
    print(
        "PASS: alpha grid, finite-sample quantiles, monotone coverage/area and miss denominators."
    )
    print("PASS: dedicated CPU timings, split integrity, aggregate misses and three figures.")


if __name__ == "__main__":
    main()
