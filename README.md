# ConformalEdge-OD

[![CI](https://github.com/Parths-29/ConformalEdge-OD/actions/workflows/ci.yml/badge.svg)](https://github.com/Parths-29/ConformalEdge-OD/actions/workflows/ci.yml)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

**Author and project owner: [Parth Sharma](https://github.com/Parths-29).**

An open-source benchmark investigating how ONNX quantization changes the localization
coverage of YOLOv8 on autonomous-driving corner cases, and whether split conformal
recalibration recovers the requested matched-box coverage.

**Status: full pipeline implemented; real benchmark execution and demo validation in progress.**
This repository is being built in six review-gated phases. It is not yet a completed benchmark.
Demo GIF: TBD after the real inference application is implemented; see [recording plan](docs/demo.md).

## Motivation

Edge deployment trades numerical precision for inference efficiency.
Driving corner cases make it useful to measure how that trade affects localization uncertainty.
This project will compare raw predictions with calibrated box margins while reporting missed detections separately.

## Benchmark

All model measurements are **TBD**. No synthetic or inferred performance numbers are reported.
Future rows must be generated from `scripts/run_benchmark.py` outputs.

| Model / precision | Latency p50 / p95 | mAP@0.5 | C-mAP@0.10 | Coverage day / night | Area inflation % | Novel-class miss rate |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8n / FP32 | TBD | TBD | TBD | TBD | TBD | TBD |
| YOLOv8n / FP16 | TBD | TBD | TBD | TBD | TBD | TBD |
| YOLOv8n / static INT8 QDQ | TBD | TBD | TBD | TBD | TBD | TBD |

## Key findings

Model findings: TBD; models have not been exported or measured yet.
Box calibration concerns localization of matched true positives; it cannot recover missed detections.

## Reproduce in three commands

From the project root, with Python 3.10+ (a virtual environment is recommended):

```powershell
python -m pip install -e ".[dev]"
python scripts/prepare_coda.py
python scripts/run_benchmark.py
```

The last command intentionally raises `NotImplementedError` until Phases 2–5 are implemented.
It currently produces no metrics or figures. Phase 1 downloads only the official CODA2022
validation ZIP. If access fails, it stops; no replacement dataset is used.

For a manually obtained official release:

```powershell
python scripts/prepare_coda.py --annotations "D:/CODA/val/annotations.json" --images "D:/CODA/val/images"
```

Review the [dataset terms](https://coda-dataset.github.io/about.html) before use.
Local data, annotations, split IDs, models and prediction caches are ignored by Git.
The code is MIT; CODA and its derived research outputs have separate terms.

## Development and checkpoints

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

1. Data preparation, split integrity and real category mapping.
2. FP32/FP16/static INT8 ONNX export and measured raw mAP.
3. Parquet prediction cache and batch-one latency.
4. Hungarian matching, split conformal math, C-mAP and coverage tests.
5. Ablations, tables and figures.
6. Gradio demo, documentation and CI verification.

See [checkpoint report](docs/phase1_status.md), [decisions](docs/decisions.md),
[class mapping](docs/class_mapping.md) and [results](docs/results.md).
`v0.1.0` will only be tagged after Phases 1–5 are complete.

## Limitations

The proposed subset is small, CODA and COCO class semantics differ, and the planned detector
family is limited to YOLOv8. CPU timings depend on hardware, runtime support, thread settings
and warm-up. See [full limitations](docs/limitations.md).

## Citations

- [CODA dataset and paper](https://coda-dataset.github.io/): Li et al., ECCV 2022.
- [C-mAP paper](https://proceedings.mlr.press/v266/zouzou25a.html): Zouzou et al.,
  *Robust Vision-Based Runway Detection through Conformal Prediction and Conformal mAP*, COPA 2025.
- [puncc](https://github.com/deel-ai/puncc): conformal prediction library to assess in Phase 4.
- [CODS](https://github.com/leoandeol/cods): conformal object-detection reference to review in Phase 4.

Project citation metadata: [CITATION.cff](CITATION.cff).
