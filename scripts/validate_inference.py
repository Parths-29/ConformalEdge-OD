"""Check exported FP32 decoding against the official PyTorch predictor on PTQ images."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from conformal_edge.data import write_json
from conformal_edge.detector import Detector, read_rgb
from conformal_edge.matcher import match_boxes, overlaps

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "artifacts/models/ultralytics")
    from ultralytics import YOLO

    config = yaml.safe_load((ROOT / "configs/coda_eval.yaml").read_text())
    torch.set_num_threads(config["ort_threads"])
    provenance = json.loads((ROOT / "data/coda/prepared/provenance.json").read_text())
    data = json.loads(Path(provenance["annotations"]).read_text())
    images = {image["id"]: image for image in data["images"]}
    splits = json.loads((ROOT / "data/coda/prepared/splits.json").read_text())["splits"]
    reference = YOLO(str(ROOT / "artifacts/models/yolov8n.pt"))
    exported = Detector(ROOT / "artifacts/models/yolov8n_fp32.onnx", config)
    rows = []
    for image_id in splits["ptq_calibration"][:3]:
        rgb = read_rgb(Path(provenance["images"]) / images[image_id]["file_name"])
        p, scores, classes = exported.predict(rgb)
        keep = scores >= config["detection_confidence"]
        p, scores, classes = p[keep], scores[keep], classes[keep]
        result = reference.predict(
            rgb[:, :, ::-1].copy(),
            imgsz=config["image_size"],
            rect=False,
            conf=config["detection_confidence"],
            iou=config["nms_iou"],
            max_det=config["max_detections"],
            device="cpu",
            verbose=False,
        )[0].boxes
        g = result.xyxy.cpu().numpy()
        pairs = match_boxes(p, g, classes, result.cls.cpu().numpy(), 0.99)
        if len(pairs) < 0.99 * max(len(p), len(g)):
            raise RuntimeError(f"ONNX/PyTorch parity failed for image {image_id}")
        iou, _ = overlaps(p, g)
        delta = (
            float(np.max(np.abs(scores[pairs[:, 0]] - result.conf.cpu().numpy()[pairs[:, 1]])))
            if len(pairs)
            else 0
        )
        if delta > 0.005:
            raise RuntimeError("ONNX/PyTorch confidence mismatch exceeds tolerance")
        rows.append(
            {
                "image_id": image_id,
                "onnx_detections": len(p),
                "pytorch_detections": len(g),
                "matched_at_iou_0_99": len(pairs),
                "max_confidence_difference": delta,
                "minimum_matched_iou": float(iou[pairs[:, 0], pairs[:, 1]].min())
                if len(pairs)
                else None,
            }
        )
    write_json(ROOT / "results/inference_parity.json", rows)
    print(json.dumps(rows, indent=2))
    print("FP32 ONNX preprocessing/decoding agrees with the official PyTorch predictor.")


if __name__ == "__main__":
    main()
