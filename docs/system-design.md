# System design

ConformalEdge-OD compares detector precision and calibrated localization on the official
CODA2022 validation release. The pipeline keeps PTQ data, conformal calibration data, and
test data separate. Dataset files, exported model weights, and prediction caches stay local.

## End-to-end flow

```mermaid
flowchart LR
  subgraph DATA[Local CODA2022 data]
    D[Official validation release]
    P[Validate annotations and image hashes]
    S[Deduplicate and stratify<br/>seed 42]
    D --> P --> S
    S -->|200 images| PTQ[PTQ calibration split]
    S -->|500 images| CAL[Conformal calibration split]
    S -->|1,500 images| TEST[Test split]
  end

  subgraph MODELS[Model export]
    W[Official pretrained YOLOv8n]
    F32[FP32 ONNX]
    F16[FP16-storage ONNX]
    I8[Static INT8 QDQ ONNX]
    W --> F32
    F32 --> F16
    F32 -->|PTQ split only| I8
  end

  PTQ --> I8

  subgraph CALIBRATION[Image-block conformal calibration]
    CM[CPU ONNX inference]
    MATCH[Class-aware Hungarian match<br/>IoU at least 0.5]
    SCORE[Outward localization errors<br/>max box score per image]
    Q[Finite-sample quantile<br/>selected by alpha]
    CAL --> CM --> MATCH --> SCORE --> Q
  end

  F32 --> CM
  F16 --> CM
  I8 --> CM

  subgraph EVAL[Test evaluation]
    TI[CPU ONNX inference<br/>same test split]
    RAW[Raw mAP and miss rates]
    EXPAND[Expand matched-class boxes<br/>with calibrated margin]
    METRICS[Coverage, C-mAP,<br/>area inflation, domain slices]
    TEST --> TI
    TI --> RAW
    TI --> EXPAND --> METRICS
    Q --> EXPAND
  end

  F32 --> TI
  F16 --> TI
  I8 --> TI

  subgraph DEMO[Gradio application]
    INPUT[Upload image or local CODA ID]
    APP[Selected ONNX model<br/>runs on CPU]
    VIEW[Overlay and status]
    INPUT --> APP --> VIEW
    VIEW --> LEGEND[Red: local ground truth<br/>Blue: raw detections<br/>Green: calibrated mapped-class boxes]
  end

  F32 --> APP
  F16 --> APP
  I8 --> APP
  Q --> APP
```

## Important boundaries

- Static INT8 ranges use only the 200-image PTQ split. Calibration scores use only the
  separate 500-image conformal split. The 1,500-image test split is reserved for evaluation.
- The detector is COCO-pretrained YOLOv8n; the pipeline does not train or fine-tune it on CODA.
- Matching is fixed before boxes are expanded. Calibration cannot turn a missed object into
  a detection. Unmapped classes are not given green conformal boxes.
- The nominal conformal statement is conditional on eligible, exchangeable images. Scene
  correlation and domain shifts limit formal guarantees; measured coverage is reported as an
  empirical result, not a driving-safety claim.
- In the demo, an uploaded image has no ground truth. Red boxes are shown only when the local
  CODA image and its annotations are available.

See [methodology](methodology.md), [measured results](results.md), and the
[phase report](phases.md) for implementation and evaluation details.
