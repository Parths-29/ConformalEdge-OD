"""Generate all published model numbers and plots from benchmark CSVs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_report(tables: dict, config: dict, root: Path):
    result = root / "results"
    # Read persisted values rather than a separate handwritten copy of a result table.
    summary = pd.read_csv(result / "summary.csv")
    conformal = pd.read_csv(result / "conformal.csv")
    slices = pd.read_csv(result / "slices.csv")
    transfer = pd.read_csv(result / "transfer_ablation.csv")
    extra = pd.read_csv(result / "extra_inflation.csv")
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140}
    )
    colors = dict(zip(summary.precision, ("#2563eb", "#e9781b", "#159b7a", "#8b5fc7")))
    figure_dir = result / "figures"
    figure_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for axis, method in zip(axes, ("additive", "multiplicative")):
        for precision in summary.precision:
            part = conformal[
                (conformal.precision == precision) & (conformal.method == method)
            ].sort_values("target_coverage")
            axis.plot(
                part.target_coverage,
                part.coverage,
                "o-",
                color=colors[precision],
                label=f"{precision.upper()} box",
            )
            axis.plot(
                part.target_coverage,
                part.image_coverage,
                "s--",
                color=colors[precision],
                alpha=0.65,
                label=f"{precision.upper()} image",
            )
        axis.plot([0.7, 1], [0.7, 1], ":", color="#555555", label="nominal")
        axis.set(
            title=method.title(),
            xlabel="Requested coverage",
            ylabel="Empirical coverage",
            xlim=(0.68, 0.92),
            ylim=(0.65, 1.005),
        )
        axis.grid(alpha=0.15)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Split conformal: matched localization on CODA2022")
    fig.savefig(figure_dir / "coverage.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    part = transfer[(transfer.method == "additive") & np.isclose(transfer.alpha, 0.1)]
    labels = [f"{r.precision}\n{r.calibration_source} margins" for r in part.itertuples()]
    axes[0].bar(labels, part.coverage * 100, color=[colors[r.precision] for r in part.itertuples()])
    axes[0].axhline(90, ls=":", color="#555555")
    axes[0].set(
        title="INT8: transferred vs recalibrated", ylabel="Matched-box coverage (%)", ylim=(0, 100)
    )
    axes[1].bar(
        summary.precision.str.upper(),
        summary.area_inflation_pct,
        color=[colors[p] for p in summary.precision],
    )
    axes[1].set(title="Additive margins at alpha = 0.10", ylabel="Mean box-area inflation (%)")
    for axis in axes:
        axis.grid(axis="y", alpha=0.15)
    fig.savefig(figure_dir / "transfer_inflation.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    labels = ["daytime", "night", "clear", "adverse", "overcast"]
    width = 0.8 / len(summary)
    for j, precision in enumerate(summary.precision):
        part = slices[
            (slices.precision == precision)
            & (slices.method == "additive")
            & np.isclose(slices.alpha, 0.1)
        ]
        values, miss_values = [], []
        for label in labels:
            axis_name = "period" if label in ("daytime", "night") else "weather_group"
            row = part[(part.axis == axis_name) & (part["slice"] == label)].iloc[0]
            values.append(row.coverage * 100)
            miss_values.append(row.novel_miss_rate * 100)
        x = np.arange(len(labels)) + (j - (len(summary) - 1) / 2) * width
        axes[0].bar(x, values, width, label=precision.upper(), color=colors[precision])
        axes[1].bar(x, miss_values, width, label=precision.upper(), color=colors[precision])
    for axis in axes:
        axis.set_xticks(np.arange(len(labels)), labels, rotation=15)
        axis.grid(axis="y", alpha=0.15)
        axis.set_ylim(0, 100)
    axes[0].set(title="Matched-box coverage", ylabel="Coverage (%)")
    axes[0].axhline(90, ls=":", color="#555555")
    axes[1].set(title="Annotated novel-obstacle misses", ylabel="Class-agnostic miss rate (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Domain drift: additive calibration, alpha = 0.10")
    fig.savefig(figure_dir / "domain_drift.png")
    plt.close(fig)
    table = [
        "| Model / precision | CPU inference p50 / p95 (ms) | mAP@0.5 (%) | C-mAP@0.10 (%) | Coverage day / night (%) | Area inflation (%) | Novel-class miss rate (%) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary.itertuples():
        table.append(
            f"| {row.model} / {row.precision.upper()} | {row.inference_p50_ms:.2f} / "
            f"{row.inference_p95_ms:.2f} | {100 * row.map50:.2f} | {100 * row.cmap50:.2f} | "
            f"{100 * row.coverage_day:.2f} / {100 * row.coverage_night:.2f} | "
            f"{row.area_inflation_pct:.2f} | {100 * row.novel_miss_rate:.2f} |"
        )
    fp32 = summary[summary.precision == "fp32"].iloc[0]
    int8 = summary[summary.precision == "int8"].iloc[0]
    additive = extra[(extra.precision == "int8") & (extra.method == "additive")].iloc[0]
    findings = (
        f"- INT8 changes model-only CPU p50 latency by {100 * (int8.inference_p50_ms / fp32.inference_p50_ms - 1):+.2f}% versus FP32 in the balanced timing run.\n"
        f"- Static INT8 changes common-class mAP@0.5 by {100 * (int8.map50 - fp32.map50):+.2f} percentage points versus FP32.\n"
        f"- At alpha 0.10, INT8 matched-box coverage is {100 * int8.coverage:.2f}%; simultaneous matched-image coverage is {100 * int8.image_coverage:.2f}%.\n"
        f"- On the same INT8 matched boxes, FP32 margins give {100 * additive.transfer_coverage:.2f}% coverage; INT8 recalibration gives {100 * additive.recalibrated_coverage:.2f}%.\n"
        f"- Recalibration changes mean area inflation on those same boxes by {additive.same_int8_boxes_extra_area_percentage_points:+.2f} percentage points. A negative value means INT8 needs less inflation in this run.\n"
        f"- INT8 misses {100 * int8.novel_miss_rate:.2f}% of annotated novel obstacles at the configured detection threshold; localization calibration does not recover them."
    )
    readme = f"""# ConformalEdge-OD

[![CI](https://github.com/Parths-29/ConformalEdge-OD/actions/workflows/ci.yml/badge.svg)](https://github.com/Parths-29/ConformalEdge-OD/actions/workflows/ci.yml)
[![Original code: MIT](https://img.shields.io/badge/original_code-MIT-blue.svg)](LICENSE)

**Author and project owner: [Parth Sharma](https://github.com/Parths-29).**

Measured YOLOv8n ONNX quantization and split-conformal localization on CODA2022 driving corner cases.
Original project code is MIT; upstream models/dependencies and CODA retain their own licenses.

## Motivation

Edge deployment trades numerical precision for inference efficiency.
Driving corner cases make it useful to measure how that trade affects localization uncertainty.
This benchmark compares raw predictions and calibrated margins while reporting missed detections separately.

## Benchmark

Generated by `python scripts/run_benchmark.py` from [summary.csv](results/summary.csv).
Values are rounded to two decimal places. Coverage/area/C-mAP use **additive** margins at alpha 0.10;
C-mAP requires IoU >= 0.5 AND IoA = 1. Raw mAP uses the official COCO evaluator on the four mapped common classes.
Latency is batch-one CPU model execution, excluding preprocessing/postprocessing; full pipeline timings are also in the CSV.
The main latency comparison uses the same seeded test-image subset for every precision; sample counts are in `results/latency.csv`.
Balanced rounds place each precision in every run position; per-round timings are in `results/latency_rounds.csv`.
FP16 denotes an FP16 storage graph with CPU precision promotion, **not native FP16 arithmetic**.
Static INT8 QDQ also uses mixed integer/floating CPU kernels; the graph audit records actual operator fusion.

{chr(10).join(table)}

## Key findings

{findings}

These are observations, not evidence of driving safety. Quantization need not cause coverage collapse.
See [full results](docs/results.md), [methodology](docs/methodology.md),
[class mapping](docs/class_mapping.md), [provenance](results/environment.json), and [phase report](docs/phases.md).

![Coverage](results/figures/coverage.png)
![Margin transfer and inflation](results/figures/transfer_inflation.png)
![Domain drift](results/figures/domain_drift.png)

## Reproduce in three commands

Use Python 3.10+, ideally a virtual environment, from the repository root:

```powershell
python -m pip install -e ".[dev]"
python scripts/prepare_coda.py
python scripts/run_benchmark.py
```

The first run downloads official pretrained weights, exports models, calibrates static INT8
using only the PTQ split, and caches predictions in ignored Parquet files. Calibration/ablations run
from those caches. Later invocations reuse verified caches. To recompute from scratch, use a fresh clone
and repeat the commands. For a statistics-only rerun: `python scripts/run_benchmark.py --stage evaluate`.
Latency will vary across hardware/runs; the stored run's CSVs and README agree exactly after rounding.

## Interactive demo

```powershell
python app.py
```

Choose an uploaded image or a local dataset image, precision, additive/multiplicative method and alpha.
The app runs actual ONNX inference: red ground truth when available, blue raw boxes, green conformal boxes.
The UI explains that missed detections stay missed. [Hugging Face CPU deployment and GIF instructions](docs/demo.md).
Demo GIF: not distributed because the CODA terms restrict redistribution; record with permitted media.

## Validation

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Tests exercise finite-sample ranks, exchangeable synthetic coverage, geometry, matching, data integrity,
C-mAP containment and agreement of ordinary AP with the official evaluator. Synthetic fixtures are never model results.

## Limitations

This is a subset of one corner-case dataset and a single detector family. COCO-to-CODA class mismatch
restricts common-class evaluation; byte deduplication does not establish scene independence.
Pooled conformal validity requires exchangeability; stratification, correlated scenes and domain shifts limit
formal claims. CPU FP16 graphs may execute promoted FP32 operations. [Full limitations](docs/limitations.md).

## Citations

- [CODA](https://coda-dataset.github.io/): Li et al., ECCV 2022.
- [C-mAP](https://proceedings.mlr.press/v266/zouzou25a.html): Zouzou et al., COPA 2025.
- [puncc](https://github.com/deel-ai/puncc): conformal-prediction library; see methodology for direct image-block implementation rationale.
- [CODS](https://github.com/leoandeol/cods): conformal object-detection/segmentation reference.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics): pretrained detector and export dependency.
- [ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html): static QDQ quantization.

[CITATION.cff](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [GitHub Project permission/setup](docs/github_setup.md)
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    report = f"""# Measured results

Generated by `scripts/run_benchmark.py`; all values below come from persisted CSVs.
The main table uses additive margins at alpha 0.10 and matched detections above the configured confidence threshold.

{chr(10).join(table)}

## Findings

{findings}

## Reading the outputs

- `summary.csv`: main comparison, including both model-only and full pipeline latency.
- `latency.csv`: dedicated shared-image timing pass, sample counts and execution settings.
- `conformal.csv`: both margin methods, all alphas, matched box/image coverage, image binomial intervals, C-mAP and common-class misses.
- `slices.csv`: raw period/weather and grouped weather slices with sample counts.
- `transfer_ablation.csv`: FP32 margins vs recalibration on identical INT8 test matches.
- `extra_inflation.csv`: signed margin/area differences at the nominal coverage target.
- `ap_per_class.csv`: official COCO AP@0.5 by mapped category.
- `misses.csv`: class-agnostic miss counts by category/domain using all original detector classes; image IDs stay local.
- `model_graphs.json`: graph operators/dtypes and runtime-optimized CPU precision inventory.
- `environment.json`: software/provider/configuration and annotation/split provenance.
- `calibration.json`: anonymous image-block score distributions, enabling the demo alpha slider.

Percentages in prose are rounded; CSVs store fractions unless a column explicitly ends in `_pct`.
Area inflation averages `(expanded_area/raw_area - 1)*100` across matched TPs and can be large for tiny objects.
Conformal rectangles are evaluated before clipping to the image boundary; the demo clips only their drawing.
Confidence intervals are descriptive binomial intervals over images, not certificates under scene correlation or stratified sampling.
No increase or collapse is forced into the results.
"""
    (root / "docs/results.md").write_text(report, encoding="utf-8")
