"""Real ONNX CPU inference with calibrated margins; no fabricated predictions."""

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
import yaml
from PIL import Image, ImageDraw

from conformal_edge.calibrator import finite_quantile, inflate
from conformal_edge.detector import Detector, read_rgb

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def resources():
    config = yaml.safe_load((ROOT / "configs/coda_eval.yaml").read_text())
    path = ROOT / "results/calibration.json"
    if not path.exists():
        raise gr.Error("Run python scripts/run_benchmark.py before using the demo.")
    calibration = json.loads(path.read_text())
    provenance_path = ROOT / "data/coda/prepared/provenance.json"
    metadata, annotations, image_root = {}, {}, None
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        annotation_path = Path(provenance["annotations"])
        if annotation_path.exists():
            data = json.loads(annotation_path.read_text())
            metadata = {str(i["id"]): i for i in data["images"]}
            image_root = Path(provenance["images"])
            for ann in data["annotations"]:
                annotations.setdefault(str(ann["image_id"]), []).append(ann)
    return config, calibration, metadata, annotations, image_root


@lru_cache(maxsize=3)
def detector(precision):
    path = ROOT / f"artifacts/models/yolov8n_{precision}.onnx"
    if not path.exists():
        raise gr.Error(
            f"Missing {precision} model. Run the benchmark or package the exported models."
        )
    return Detector(path, resources()[0])


def draw_box(draw, box, color, width, image_size):
    x1, y1, x2, y2 = np.clip(box, 0, [*image_size, *image_size])
    draw.rectangle((float(x1), float(y1), float(x2), float(y2)), outline=color, width=width)


def predict(upload, local_id, precision="int8", method="additive", alpha=0.1):
    config, calibration, metadata, annotations, image_root = resources()
    ground_truth = []
    if upload is not None:
        rgb = np.asarray(upload, dtype=np.uint8)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[:, :, None], 3, axis=2)
        rgb = rgb[:, :, :3]
        source = "Uploaded image (no ground truth supplied)"
    elif local_id and str(local_id) in metadata and image_root is not None:
        image_meta = metadata[str(local_id)]
        rgb = read_rgb(image_root / image_meta["file_name"])
        ground_truth = annotations.get(str(local_id), [])
        source = f"CODA image {local_id}: {image_meta['period']}, {image_meta['weather']}"
    else:
        raise gr.Error("Upload an image or enter an available local CODA image ID.")
    boxes, scores, classes = detector(precision).predict(rgb)
    keep = scores >= config["detection_confidence"]
    boxes, classes = boxes[keep], classes[keep]
    common_boxes = boxes[np.isin(classes, [0, 2, 5, 7])]
    scores_cal = calibration["models"][precision][method]["scores"]
    margin = finite_quantile(scores_cal, float(alpha))
    adjusted = inflate(common_boxes, margin, method)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for ann in ground_truth:
        x, y, width, height = ann["bbox"]
        draw_box(draw, [x, y, x + width, y + height], "#ef4444", 3, image.size)
    for expanded in adjusted:
        draw_box(draw, expanded, "#18ad69", 3, image.size)
    for raw in boxes:
        draw_box(draw, raw, "#2685ff", 2, image.size)
    return image, (
        f"{source}\n{precision.upper()} CPU | {method} | alpha={alpha:.2f} | margin={margin:.4g}\n"
        f"{len(boxes)} raw detections at confidence >= {config['detection_confidence']}; "
        f"{len(common_boxes)} mapped-common boxes receive margins.\n"
        "Red: available ground truth, blue: raw, green: conformal.\n"
        "Margins were calibrated on CODA matched true positives. "
        "They do not recover missed objects "
        "or guarantee coverage for arbitrary uploads. FP16 is a CPU-promoted storage graph."
    )


def build_app():
    with gr.Blocks(title="ConformalEdge-OD") as demo:
        gr.Markdown(
            "# ConformalEdge-OD\n"
            "Real quantized detection and localization uncertainty — Parth Sharma"
        )
        gr.Markdown(
            "Upload your own image, or enter a local CODA image ID. "
            "Only mapped common classes receive margins. "
            "Red ground truth is available for local data."
        )
        with gr.Row():
            upload = gr.Image(label="Upload image", type="numpy")
            result = gr.Image(label="Red ground truth · Blue raw · Green conformal", type="pil")
        local_id = gr.Textbox(
            label="Local CODA image ID (used when no upload is selected)", value="1"
        )
        with gr.Row():
            precision = gr.Radio(["fp32", "fp16", "int8"], value="int8", label="Precision graph")
            method = gr.Radio(
                ["additive", "multiplicative"], value="additive", label="Margin method"
            )
            alpha = gr.Slider(0.1, 0.3, value=0.1, step=0.01, label="Miscoverage alpha")
        button = gr.Button("Run detection", variant="primary")
        status = gr.Textbox(label="Measured model and calibration details", lines=6)
        inputs = [upload, local_id, precision, method, alpha]
        button.click(predict, inputs=inputs, outputs=[result, status], api_name="detect")
        for control in (precision, method, alpha):
            control.change(predict, inputs=inputs, outputs=[result, status])
    return demo


if __name__ == "__main__":
    host = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    build_app().launch(server_name=host, share=False)
