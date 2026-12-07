# Gradio demo and CPU Space deployment

After the benchmark has produced real models and calibration scores:

```powershell
python app.py
```

The app opens on a project landing page with recorded INT8 benchmark metrics. Use the
“Try the live detector” link to jump to the workbench. Choose a local CODA image ID or upload an image,
select FP32 / FP16 / static INT8, choose additive / multiplicative margins and adjust alpha.
The button and controls execute the selected ONNX model on CPU. Red boxes are available
ground truth, blue boxes are actual detector outputs, green boxes are calibrated margins.
Only the four mapped common classes receive margins. The UI never claims that missed
objects were recovered. Ground truth is absent for arbitrary uploads.

## Package a Hugging Face Space

```powershell
python scripts/package_space.py --output work/hf-space
```

The package includes the three ONNX graphs, original inference source, configuration,
calibration score distributions and lightweight runtime requirements. It excludes PyTorch,
the training/export stack, dataset images, dataset annotations and local paths. No Space
is published automatically. Sign in to your Hugging Face account, create a **Gradio / CPU**
Space, and upload the generated package, preserving its folder layout. The generated
README contains the Space SDK metadata. The app uses the Space's public bind address
only when `SPACE_ID` is present; local launches bind to loopback.

Model artifacts retain the Ultralytics licensing terms. Include the upstream model license
and provenance before distributing the package; see [third-party notices](../THIRD_PARTY_NOTICES.md).
Local dataset ID mode is unavailable on the Space, so use uploaded, independently permitted images.

## Record a demo GIF

Use an image you can redistribute. Record a short screen capture showing a real detection,
the precision switch, the method switch and alpha changing the green boxes. Preserve raw
blue predictions and state that calibration applies to matched localization. Export a small
GIF and link it from the README, without describing it as a benchmark measurement.
CODA restricts dataset redistribution, so no CODA imagery/GIF is committed by this project.
