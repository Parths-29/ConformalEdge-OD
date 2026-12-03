"""Package exported inference artifacts for a CPU Hugging Face Gradio Space."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work/hf-space")
    args = parser.parse_args()
    required = [
        "app.py",
        "configs/coda_eval.yaml",
        "results/calibration.json",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "licenses/Ultralytics-AGPL-3.0.txt",
        "artifacts/models/weights.json",
        "src/conformal_edge/__init__.py",
        "src/conformal_edge/calibrator.py",
        "src/conformal_edge/matcher.py",
        "src/conformal_edge/detector.py",
    ]
    required += [f"artifacts/models/yolov8n_{p}.onnx" for p in ("fp32", "fp16", "int8")]
    for filename in required:
        if not (ROOT / filename).is_file():
            raise FileNotFoundError(f"Missing {filename}; run the benchmark first")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be absent or empty; refusing to overwrite a Space package")
    for filename in required:
        target = args.output / filename.replace("src/", "", 1)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / filename, target)
    (args.output / "requirements.txt").write_text(
        "gradio==6.33.0\nonnxruntime==1.22.0\nnumpy==1.26.4\nscipy==1.15.3\n"
        "Pillow==11.2.1\nopencv-python-headless==4.11.0.86\nPyYAML==6.0.2\n",
        encoding="utf-8",
    )
    (args.output / "README.md").write_text(
        "---\ntitle: ConformalEdge-OD\nemoji: 🚗\ncolorFrom: blue\ncolorTo: green\n"
        "sdk: gradio\nsdk_version: 6.33.0\napp_file: app.py\npython_version: '3.11'\n---\n"
        "# ConformalEdge-OD — Parth Sharma\n"
        "Original code: MIT. YOLOv8 weights: upstream Ultralytics AGPL-3.0.\n"
        "No CODA images/annotations are included. Upload independently permitted images.\n"
        "Project source: https://github.com/Parths-29/ConformalEdge-OD\n"
        "Calibration scores are derived from CODA2022 for matched-common localization.\n"
        "CODA dataset and credit: https://coda-dataset.github.io/\n"
        "Dataset/derived-output terms: https://coda-dataset.github.io/about.html\n",
        encoding="utf-8",
    )
    print(f"CPU Space package created: {args.output.resolve()}")


if __name__ == "__main__":
    main()
