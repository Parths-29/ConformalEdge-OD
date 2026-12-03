# Phase 1 checkpoint: ready for review

Historical checkpoint. The user subsequently authorized all remaining phases; see
[the full phase report](phases.md) for the current implementation state.

Project owner: Parth Sharma (@Parths-29). Local project:
`C:/Users/Admin/Desktop/ConformalEdge-OD`.

## What works: actual commands and output

Installed in the project-local Python 3.11.9 virtual environment:

```text
python -m pip install -e ".[dev]"
Successfully built conformal-edge-od
Successfully installed conformal-edge-od-0.0.1 (and dependencies)

python scripts/prepare_coda.py
status: prepared
images: 4884
annotations: 40835
declared_categories: 29
observed_categories: 29
seed: 42
id_overlap: 0
filename_overlap: 0
cross_split_content_overlap: 0
ptq_calibration: 200
conformal_calibration: 500
test: 1500

python -m ruff check .
All checks passed!
python -m ruff format --check .
5 files already formatted
python -m pytest -q
9 passed in 0.29s
python -m pip check
No broken requirements found.
```

Preparation output above is condensed from the actual emitted JSON. Full aggregates and
annotation SHA-256 are in [the data report](../results/phase1_data_report.json).
The original archive was downloaded from the link on
https://coda-dataset.github.io/download.html; no substitute dataset was used.
Every referenced image was checked for existence/nonzero size. Annotation references,
IDs, filenames, category names, dimensions, boxes and domain labels were validated.

The real category inventory, counts and mapping are in [class_mapping.md](class_mapping.md).

| COCO class | COCO ID | YOLO index | CODA class | Actual CODA ID |
| --- | --- | --- | --- | --- |
| person | 1 | 0 | pedestrian | 1 |
| car | 3 | 2 | car | 3 |
| bus | 6 | 5 | bus | 7 |
| truck | 8 | 7 | truck | 4 |

Cyclist and tricycle remain unmapped common; tram is absent. They are never relabeled novel.
The synthetic logic tests cover stratification/reproducibility/rounding, disjoint IDs,
byte duplicates, path traversal, absent common vs missing mapped categories, file/tag validation
and annotation references. They are not model measurements. The tested dependency environment
is captured in `requirements-phase1.lock`.

## Failures resolved and evidence-driven decisions

Initial validation stopped because the actual tags differ from the website examples.
The file uses daytime/night/dawn&dusk and clear/overcast/rainy/snowy. The config now records
these actual values and preserves raw labels for stratification. Twilight and overcast remain
separate; adverse groups rainy and snowy. The spelling `suitcace` is preserved as supplied.

The first content check caught identical images crossing ID-based splits. The official release
contains 18 duplicate groups, leaving 4,866 unique frames after excluding 18 duplicate records.
Ten duplicate groups have conflicting domain labels. Preparation now keeps the lowest image ID
per SHA-256, with that record's tags and annotations, before sampling. The final run passes all
overlap checks. See [decisions](decisions.md) and [limitations](limitations.md).

## What is unimplemented

ONNX export/quantization, raw mAP, prediction caching, latency, matching, conformal calibration,
C-mAP, ablations, figures and Gradio are pending later phases. No model measurements are claimed.

The benchmark entry point was invoked and exited with code 1:

```text
python scripts/run_benchmark.py
NotImplementedError: Benchmark not implemented: Phase 1 review is required before Phases 2-5.
No model results have been measured.
```

At that checkpoint, the explicit `NotImplementedError` was the only stub, model tables were
TBD, and no release tag existed. These historical limitations were resolved in later phases;
see the current phase report.

## GitHub setup

The repository is public. The eight requested topics and six phase issues were created.
New commits use Parth Sharma and the account-specific GitHub noreply email, to associate
author and committer with Parths-29. No history was rewritten; external research is cited.
Remote publication and CI are checked separately after the commit.

Project creation is blocked: the current credential has gist/repo/workflow scopes and GitHub
returned `INSUFFICIENT_SCOPES` for Projects. [Exact setup commands](github_setup.md) are provided.

## Remaining uncertainty and checkpoint

Content-disjoint splits do not establish scene independence or exchangeability. Duplicate label
conflicts and sparse snow strata limit domain claims. Phase 2 must pin and validate the ML stack
and ONNX execution providers. Phase 4 must verify C-mAP against the primary paper and assess puncc.

Stop for the user's Phase 1 review before beginning Phase 2, as requested in the project brief.
