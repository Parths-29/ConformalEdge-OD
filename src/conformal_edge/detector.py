"""Identical preprocessing and postprocessing for all ONNX precision variants."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)


def preprocess(image: np.ndarray, size: int = 640):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a nonempty RGB image")
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    resized_width, resized_height = round(width * ratio), round(height * ratio)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    left = round((size - resized_width) / 2 - 0.1)
    top = round((size - resized_height) / 2 - 0.1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, (ratio, left, top, width, height)


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode(output: np.ndarray, transform: tuple, config: dict) -> tuple:
    raw = np.asarray(output)[0]
    if raw.shape[0] != 84:
        raise ValueError(f"Expected YOLOv8 COCO output (1,84,N), got {output.shape}")
    raw = raw.T.astype(np.float32)
    classes = raw[:, 4:].argmax(axis=1)
    scores = raw[np.arange(len(raw)), classes + 4]
    keep = np.flatnonzero(scores >= config["ap_confidence"])
    if not len(keep):
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
    keep = keep[np.argsort(-scores[keep], kind="stable")[:30000]]
    xywh = raw[keep, :4].copy()
    xywh[:, :2] -= xywh[:, 2:] / 2
    indices = cv2.dnn.NMSBoxesBatched(
        xywh.tolist(),
        scores[keep].tolist(),
        classes[keep].tolist(),
        config["ap_confidence"],
        config["nms_iou"],
    )
    selected = np.asarray(indices, dtype=int).reshape(-1)[: config["max_detections"]]
    boxes = xywh[selected].astype(np.float64)
    boxes[:, 2:] += boxes[:, :2]
    ratio, left, top, width, height = transform
    boxes -= np.array([left, top, left, top])
    boxes /= ratio
    boxes = np.clip(boxes, 0, [width, height, width, height])
    valid = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    return boxes[valid], scores[keep[selected]][valid], classes[keep[selected]][valid]


def create_session(path: Path, threads: int = 4, optimized_path: Path | None = None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    if optimized_path:
        options.optimized_model_filepath = str(optimized_path)
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, model: Path, config: dict):
        self.config = config
        self.session = create_session(model, config["ort_threads"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image: np.ndarray):
        tensor, transform = preprocess(image, self.config["image_size"])
        output = self.session.run(None, {self.input_name: tensor})[0]
        return decode(output, transform, self.config)
