# Evaluation protocol

## Dataset and classes

Use only the official CODA2022 validation release, verified by the annotation hash.
Remove byte-identical duplicate frames using the lowest-ID representative, then split by
joint raw period/weather strata using seed 42. PTQ, conformal calibration and test have
200/500/1,500 images and no ID, filename or byte overlap. Scene independence is not established.
All metadata inconsistencies and stratum counts are reported by preparation.

Four common categories have defensible mappings: person/pedestrian, car, bus and truck.
Cyclist/tricycle remain unmapped common and tram is absent. Other CODA categories are novel
under CODA's definition even when COCO has a similar name. Do not infer IDs from label order.

## Inference and quantization

Official COCO-pretrained YOLOv8n weights are exported at batch one, fixed 640-square input,
ONNX opset 17. Every precision uses the same RGB letterbox, 114 padding, float normalization,
single-label decoding, class-aware NMS at 0.7 and a 300-detection cap. Cache threshold is 0.001
for AP; matched localization and miss rates use confidence 0.25 and IoU at least 0.5.
PyTorch/ONNX parity is checked separately before interpreting model quality.

Static INT8 uses ONNX Runtime `quantize_static`, QDQ, per-channel signed weights and signed
activations with MinMax ranges from only the PTQ images. Conv nodes are quantized;
other operators remain floating point. If raw INT8 mAP drops more than ten percentage points,
measure a Detect-head-excluded diagnostic and keep both rows. Do not replace the main model
with a test-selected winner. See the [ORT quantization reference](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

The FP16 conversion preserves external FP32 I/O. The CPU provider may promote unsupported
FP16 operations to FP32. Inspect both source and optimized graphs, report the promotion, and
make no native-FP16 CPU speed claim. GPU hardware presence alone does not establish a supported
GPU execution environment. Main results use CPU exclusively for a consistent comparison.

The primary latency comparison uses the same seeded sample of 100 test images per precision.
Rotate a seeded initial order over balanced rounds so each precision appears in every run
position. For the three primary graphs this gives 300 observations per precision, with ten
warm-up passes per session, batch one and four intra-op threads. Sessions run sequentially.
Record model-only p50/p95 and preprocessing/model/NMS pipeline p50/p95; publish round summaries.
The complete cache pass also retains per-image timings across all test images as diagnostics.
Disk access and RGB decode occur outside these timers. Quantization is not timed as inference.
Background load, thermals and power settings are uncontrolled hardware limitations.

## Cached matching and split conformal

Save original post-NMS predictions for every calibration/test image to typed Parquet.
All conformal calculations and plots consume cached rows. Ground truth is never an inference input.
Localization matches are class-aware Hungarian assignments maximizing valid-match count first,
then IoU, subject to the 0.5 threshold. Fix raw matches before inflation so enlarged boxes
cannot manufacture true positives for the localization-coverage calculation.

For a matched predicted xyxy box p and target g, directional outward errors are
`(p.x1-g.x1, p.y1-g.y1, g.x2-p.x2, g.y2-p.y2)`. The additive score is their maximum with zero;
the multiplicative score first divides x errors by predicted width and y errors by height.
Clamping at zero enforces outward-only inflation. A single scalar maximum handles simultaneous
four-side containment without four separate Bonferroni quantiles.

The primary calibration unit is the **image**: take the maximum box score among an image's
matched true positives. Images with no matched TP have no localization target and are excluded
from this conditional calibration population; their missed objects remain in miss-rate denominators.
With n eligible calibration images, use the ceil((n+1)*(1-alpha))-th score; return infinity
if the rank is n+1. No interpolated or clipped finite-sample rank is substituted.

For exchangeable eligible images and a fixed matching pipeline this controls the probability
that at least one matched target in the next eligible image escapes. Image-level simultaneous
coverage and object-weighted matched-box coverage are different estimands; both are reported.
The theorem does not certify this stratified, potentially scene-correlated dataset or any
individual class/domain slice. Binomial image intervals are descriptive under those caveats.

`puncc` provides useful box-wise additive/multiplicative wrappers, but its default coordinate-wise
Bonferroni wrapper does not implement this image-block maximum protocol over pre-matched caches.
Implement the finite order statistic directly to keep calibration units, empty images and
infinite margins explicit. The pinned library is retained for comparison and cited; no code
is copied from it. [puncc object-detection documentation](https://deel-ai.github.io/puncc/object_detection.html).

Inflate all mapped predictions with calibration-only margins; evaluate unbounded rectangles,
as in localization-set analysis. Clip only when rendering on an image canvas. This avoids
changing geometric containment when annotations touch or slightly exceed image boundaries.
Mean percentage area inflation is over matched TPs, so tiny boxes can dominate that mean.

## mAP, C-mAP and misses

Raw mAP@0.5 uses pycocotools with 101 recall points, area=all and maxDets=100 over the four
mapped common categories. C-mAP uses confidence-greedy one-to-one per-class assignments and
the same recall interpolation, adding full target containment (IoA=1) to IoU>=0.5 on the
expanded prediction. It penalizes both incomplete coverage and excessive expansion.
Alpha names the calibration risk, not an IoA threshold. A unit test verifies that removing
the containment condition agrees with official COCO AP on a known fixture.
Definition: [Zouzou et al., Section 4.2](https://arxiv.org/html/2505.16740v1#S4.SS2).

Class-agnostic miss rates use one-to-one matching between **all** retained detector classes
and **all** annotated objects, then count unmatched objects by CODA category group. They do
not filter predictions to mapped common classes before looking for novel obstacles.
Class-aware common misses are reported separately. No confidence boosting or box inflation
is applied to those miss rates. Novel annotations are not an exhaustive inventory of all objects.

## Ablations

Apply FP32-calibrated margins and precision-specific margins to identical INT8 matched test
boxes. Report the observed transfer change even if there is no collapse. At alpha 0.10, report
signed margin differences, own-model area changes, and the cleaner same-INT8-box area difference.
These are margins selected for a nominal target, not margins optimized on the test set to
force exactly 90% observed coverage. Never hide a failed target behind test-set tuning.

Report daytime vs night and clear vs rainy+snowy adverse slices, with twilight and overcast
kept separately. Retain raw-weather counts. Sparse snow results cannot support broad claims.
