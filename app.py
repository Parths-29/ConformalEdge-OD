"""Real ONNX CPU inference with calibrated margins; no fabricated predictions."""

import csv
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


def benchmark_snapshot():
    """Return the measured INT8 benchmark row for the landing page."""
    path = ROOT / "results/summary.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            row = next(
                (r for r in csv.DictReader(stream) if r["precision"] == "int8"), None
            )
        if row:
            return row
    return None


CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root { --ink:#11110f; --paper:#f3f2ed; --line:#b9b8b1; --acid:#d6ff3f; }
body, .gradio-container { background:var(--paper)!important; color:var(--ink)!important; }
.gradio-container { max-width:1440px!important; padding:0 5vw 64px!important; font-family:'Space Grotesk',sans-serif!important; }
#ce-nav { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--ink); padding:20px 0; font:12px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.04em; }
#ce-nav, #ce-nav *, #ce-hero, #ce-hero *, #ce-metrics, #ce-metrics *, #ce-note, #ce-note *, #ce-lab, #ce-lab * { color:var(--ink)!important; }
#ce-nav .mark { font-weight:500; } #ce-nav a { color:var(--ink); text-decoration:none; border-bottom:1px solid var(--ink); padding-bottom:4px; }
#ce-hero { display:grid; grid-template-columns:1.3fr .7fr; gap:5vw; align-items:end; padding:9vh 0 7vh; border-bottom:1px solid var(--ink); }
#ce-hero .eyebrow, .ce-kicker { font:11px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.1em; }
#ce-hero h1 { font-size:clamp(64px,10.2vw,148px); line-height:.79; letter-spacing:-.09em; margin:24px 0 0; font-weight:600; }
#ce-hero h1 span { display:block; } #ce-hero .side { font-size:17px; line-height:1.45; max-width:340px; padding-bottom:5px; }
.ce-cta { display:inline-block; margin-top:26px; padding:15px 20px; background:var(--acid); color:var(--ink)!important; border:1px solid var(--ink); text-decoration:none!important; font:12px 'DM Mono',monospace; text-transform:uppercase; }
#ce-metrics { display:grid; grid-template-columns:repeat(3,1fr); border-bottom:1px solid var(--ink); }
.ce-metric { padding:24px 22px 26px 0; border-right:1px solid var(--line); } .ce-metric:not(:first-child) { padding-left:22px; }
.ce-metric:last-child { border:0; } .ce-metric strong { display:block; font-size:clamp(30px,4vw,54px); letter-spacing:-.06em; font-weight:500; }
.ce-metric span { display:block; margin-top:6px; font:10px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.06em; }
#ce-note { display:flex; justify-content:space-between; gap:28px; padding:20px 0 8vh; font:11px 'DM Mono',monospace; line-height:1.55; }
#ce-note p { max-width:670px; margin:0; } #ce-lab { border-top:3px solid var(--ink); padding-top:26px; }
#ce-lab h2 { font-size:clamp(36px,5vw,68px); letter-spacing:-.07em; margin:10px 0 4px; }
#ce-lab .lab-intro { max-width:650px; margin:0 0 28px; }
.gradio-container .block, .gradio-container .form, .gradio-container .panel, .gradio-container .wrap { border-radius:0!important; box-shadow:none!important; }
.gradio-container input, .gradio-container textarea, .gradio-container button { border-radius:0!important; }
.gradio-container button.primary { background:var(--acid)!important; color:var(--ink)!important; border:1px solid var(--ink)!important; }
.gradio-container .image-container, .gradio-container .upload-container { border-radius:0!important; }
@media(max-width:760px) { .gradio-container{padding:0 20px 40px!important} #ce-hero{grid-template-columns:1fr;gap:30px;padding:70px 0 42px} #ce-hero h1{font-size:clamp(60px,18vw,104px)} #ce-hero .side{font-size:15px} #ce-metrics{grid-template-columns:1fr} .ce-metric,.ce-metric:not(:first-child){padding:17px 0;border-right:0;border-bottom:1px solid var(--line)} .ce-metric:last-child{border-bottom:0} #ce-note{display:block;padding-bottom:55px} #ce-note p+p{margin-top:16px} }
"""


def build_app():
    row = benchmark_snapshot()
    if row:
        metrics = (
            f"<div class='ce-metric'><strong>{float(row['map50']):.3f}</strong><span>INT8 mAP@0.5</span></div>"
            f"<div class='ce-metric'><strong>{float(row['coverage']):.1%}</strong><span>Matched-box coverage</span></div>"
            f"<div class='ce-metric'><strong>{float(row['area_inflation_pct']):.0f}%</strong><span>Mean box-area inflation</span></div>"
        )
    else:
        metrics = "<div class='ce-metric'><strong>—</strong><span>Run benchmark to load measured results</span></div>"
    with gr.Blocks(title="ConformalEdge-OD | Detection with boundaries") as demo:
        gr.HTML(
            "<nav id='ce-nav'><span class='mark'>CE—OD / PARTH SHARMA</span>"
            "<a href='#detector-lab'>Open detector lab ↓</a></nav>"
            "<section id='ce-hero'><div><div class='eyebrow'>Edge vision / Uncertainty, made visible</div>"
            "<h1><span>BOXES</span><span>WITH</span><span>BOUNDS.</span></h1></div>"
            "<div class='side'>A compact study of object detection at the edge. "
            "Quantized YOLO, calibrated localization margins, and every box shown as it is.</div>"
            "<div><a class='ce-cta' href='#detector-lab'>Try the live detector ↘</a></div></section>"
            f"<section id='ce-metrics'>{metrics}</section>"
            "<section id='ce-note'><p>One detector. Three precision graphs. "
            "Conformal margins widen mapped common-class boxes to express localization uncertainty.</p>"
            "<p>CODA2022 benchmark · INT8 · CPU<br>Results shown from this project’s recorded evaluation.</p></section>"
        )
        gr.HTML(
            "<section id='ce-lab'><div class='ce-kicker'>01 / Interactive workbench</div>"
            "<h2 id='detector-lab'>Run a detection.</h2>"
            "<p class='lab-intro'>Upload an image or use a local CODA image ID. "
            "Only mapped common classes receive calibration margins.</p></section>"
        )
        with gr.Row():
            upload = gr.Image(label="01 — Input image", type="numpy")
            result = gr.Image(label="02 — Red ground truth · Blue raw · Green conformal", type="pil")
        local_id = gr.Textbox(
            label="Local CODA image ID (used when no upload is selected)", value="1"
        )
        with gr.Row():
            precision = gr.Radio(["fp32", "fp16", "int8"], value="int8", label="Precision graph")
            method = gr.Radio(
                ["additive", "multiplicative"], value="additive", label="Margin method"
            )
            alpha = gr.Slider(0.1, 0.3, value=0.1, step=0.01, label="Miscoverage alpha")
        button = gr.Button("Run detection ↗", variant="primary")
        status = gr.Textbox(label="Model and calibration record", lines=6)
        inputs = [upload, local_id, precision, method, alpha]
        button.click(predict, inputs=inputs, outputs=[result, status], api_name="detect")
        for control in (precision, method, alpha):
            control.change(predict, inputs=inputs, outputs=[result, status])
        gr.HTML(
            "<footer style='border-top:1px solid #11110f;margin-top:56px;padding-top:18px;"
            "font:10px monospace;text-transform:uppercase;display:flex;justify-content:space-between'>"
            "<span>ConformalEdge-OD / Parth Sharma</span><span>Measured inference · CPU</span></footer>"
        )
    return demo


if __name__ == "__main__":
    host = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    build_app().launch(server_name=host, share=False, css=CSS)
