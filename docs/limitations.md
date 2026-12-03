# Limitations

## Data and statistical claims

The planned evaluation uses a stratified subset of CODA2022 validation, not its held-out test
release. Small domain strata can give unstable slice estimates. Frames may be correlated;
disjoint image IDs and byte hashes alone do not establish scene independence or exchangeability.
Document scene leakage and uncertainty before making finite-sample claims.

The actual release contains byte-identical frames with different IDs, including groups with
conflicting domain labels. Preparation removes duplicate bytes before sampling, keeping the
lowest image ID and its annotations/tags. Aggregate counts are in the Phase 1 data report.
This deterministic policy prevents content overlap but cannot resolve annotation ambiguity.

COCO-to-CODA mismatch limits common-class evaluation to defensible semantic mappings.
Cyclist, tram and tricycle remain unmapped common classes. The official validation split does
not contain every CODA novel category. Novel obstacles are not exhaustively annotated outside
road-obstructing situations, so class-agnostic miss rates apply only to annotated objects.

## Models and hardware

The planned detector family is YOLOv8; results will not establish behavior for all detectors.
CPU-only latency must identify hardware, ONNX Runtime version, execution provider, threads,
image preprocessing, postprocessing and warm-up. FP16 may lack native CPU kernels or require
mixed precision. Report actual graph types and provider behavior rather than labeling an
FP32 fallback as a successful native FP16 benchmark.

## Conformal scope

Box calibration bounds localization of matched true positives under stated assumptions.
It does not eliminate missed detections or establish driving safety. Matching thresholds,
selection bias, class mismatch and domain shift affect the coverage claim. Miss rates are
separate metrics. Formal coverage is not guaranteed by an empirical day/night comparison.

## Current implementation

Only the Phase 1 data preparation path and its synthetic logic tests are implemented.
ONNX export, measured inference, matching, conformal calibration, C-mAP, ablations and Gradio
remain unimplemented. The benchmark entry point raises `NotImplementedError` explicitly.
There are no measured model numbers, figures, models, demo media or release tags.
