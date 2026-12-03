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

## Calibration and metric scope

The primary image-block score controls simultaneous localization only for eligible images
with matched common-class true positives under an exchangeability assumption. Images without
matches do not contribute a localization score; they still contribute to missed-object counts.
Object-weighted box coverage is a different empirical estimand. The direct max-score method
differs from coordinate-wise Bonferroni implementations and must not be described as an exact
replication of their margin sizes.

C-mAP is evaluated on all cached mapped predictions down to confidence 0.001, while margins
are calibrated on matched detections at 0.25. No coverage guarantee is asserted for the lower
confidence AP population. Large margins can improve containment but lower IoU and C-mAP.
Rectangles are evaluated before display clipping, so their reported area can extend outside
the image. Small boxes can have very large relative area inflation.

## Reproduction and deployment

Exact numerical inference may vary with runtime/hardware. Latency varies with load, thermals
and power settings; published timings describe one CPU run. A GTX 1650 is present on the
development machine, but the comparison uses CPUExecutionProvider throughout and makes no
GPU latency claim. FP16 names storage precision, with CPU FP32 promotion explicitly reported.

The CPU Space package is deployable but publishing requires the user's Hugging Face account.
No CODA demo imagery is redistributed. A GitHub Project board requires an additional account
permission; exact setup commands are provided separately. YOLOv8s remains an unattempted
stretch goal; it is not silently represented by the YOLOv8n measurements.
