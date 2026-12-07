# Third-party data, models and dependencies

Original ConformalEdge-OD code is Copyright 2026 Parth Sharma under MIT.
This does not relicense external datasets, papers, libraries or model weights.

- CODA is subject to its [noncommercial dataset terms](https://coda-dataset.github.io/about.html),
  including restrictions on dataset redistribution and terms for derived outputs. No dataset
  images or original annotations are committed. The published benchmark tables, CSV aggregates,
  and figures are abstract results derived from CODA; they are shared for non-commercial use
  under CC BY-NC-SA 4.0, with attribution to Li et al., ECCV 2022 and the
  [CODA dataset](https://coda-dataset.github.io/). Adaptations of those derived results must
  retain the same attribution and share-alike terms. The dataset terms apply to these results.
- Ultralytics source and official YOLOv8 weights have [upstream licensing terms](https://www.ultralytics.com/license),
  including AGPL-3.0 and enterprise options. Exported/quantized weights are derived model artifacts;
  using an MIT wrapper does not remove upstream model obligations. They remain local by default.
- ONNX Runtime is MIT; ONNX is Apache-2.0; PyTorch/torchvision use their upstream BSD-style licenses.
- puncc is MIT. It is cited and installed; this project's image-block conformal implementation
  is original code rather than copied library source.
- C-mAP follows the cited research definition; the original authors retain credit for the metric.
- Other pinned dependencies retain their distributed license notices.

Before distributing model-containing Space packages, include the upstream model license and
preserve model provenance. Do not upload CODA images merely to create a public demo.
