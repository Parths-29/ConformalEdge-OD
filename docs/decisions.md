# Decisions

- Phase 1 was reviewed; the user then explicitly authorized continuing all remaining phases
  and reporting final results. Do not stop for intermediate review again.
- Use the existing, empty `Parths-29/ConformalEdge-OD` repository and the requested Desktop folder.
- New commits use Parth Sharma and the user's configured Git email. Do not rewrite others' history.
- Pin only dependencies needed for the implemented phase. Pin and validate the ML stack in Phase 2;
  it is deliberately not installed or claimed ready in Phase 1.
- Use direct deterministic split logic, with joint period/weather strata and largest remainders.
  Allocate in config order from the remaining pool, with seed 42 and sorted input IDs.
  Rare strata can have zero members in a small split; publish aggregate counts rather than invent tags.
- Demand the official validation release's expected image count and verify every referenced file.
  Record annotation/config hashes. Split IDs remain local, and selected image bytes are hashed to
  reject content overlap across splits. Scene-level grouping is a separate limitation.
- The official release has byte-identical frames with different IDs. Hash all images before
  splitting and keep the lowest image ID per hash. Record excluded counts and any conflicting
  domain tags. Stratify the unique pool and verify exact sizes and zero content overlap.
- Read IDs from the actual category list. Match only four semantically defensible common classes.
  Evaluate unmapped common classes separately from novel classes. YOLO indices are not COCO IDs.
- Keep dataset files and copied annotations out of Git. MIT covers original code; CODA's terms
  apply separately to data and derived outputs. Recheck permissions before distributing demo media.
- The actual annotation uses daytime/night/dawn&dusk and clear/overcast/rainy/snowy,
  unlike the website's simplified examples. Preserve raw labels for stratification.
  Define day=daytime, keep twilight separate; adverse=rainy+snowy, overcast separate.
  Snow is rare: report counts and avoid unsupported claims for that slice.
- Tram is absent from the validation category list. Require four mapped target names to exist,
  and report absent common names explicitly. Preserve the source spelling `suitcace`.
- C-mAP follows the verified paper's joint IoU/full-containment condition, with 101-point AP.
  Primary calibration uses max-directional scores and max over matched boxes per image,
  rather than the paper's separate box-wise Bonferroni coordinates. Report this difference.
  puncc's box-wise wrapper does not implement this cache-based image-block protocol, so the
  finite order statistic and inflation are implemented directly; the library remains pinned/cited.
- CPU execution was audited: FP16 Conv operands are promoted to FLOAT, and static INT8 QDQ
  uses mixed integer/float kernels. Preserve the graph inventories and make no native-FP16
  or all-INT8 CPU arithmetic claim. Upstream model licensing is documented separately.
- Use a dedicated common-image latency subset and balanced order rounds after observing
  run-to-run timing variability. Retain cache timings locally and publish per-round summaries;
  do not select a favorable single pass.
