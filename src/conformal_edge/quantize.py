"""YOLOv8 ONNX FP32, FP16 storage graph and static S8S8 QDQ export."""

import json
import os
from collections import Counter
from pathlib import Path

import onnx
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from conformal_edge.data import sha256_file, write_json
from conformal_edge.detector import create_session, preprocess, read_rgb


class ImageReader(CalibrationDataReader):
    def __init__(self, paths, input_name, image_size):
        self.paths, self.input_name, self.image_size = paths, input_name, image_size
        self.index = 0

    def get_next(self):
        if self.index >= len(self.paths):
            return None
        image = read_rgb(self.paths[self.index])
        self.index += 1
        if self.index % 25 == 0:
            print(f"PTQ calibration: {self.index}/{len(self.paths)}", flush=True)
        return {self.input_name: preprocess(image, self.image_size)[0]}

    def rewind(self):
        self.index = 0


def export_fp32(directory: Path, config: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "yolov8n_fp32.onnx"
    if path.exists():
        return path
    os.environ["YOLO_CONFIG_DIR"] = str(directory / "ultralytics")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(config["ort_threads"])

    weights = directory / "yolov8n.pt"
    if not weights.exists():
        import requests

        url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        weights.write_bytes(response.content)
    model = YOLO(str(weights))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=config["image_size"],
            opset=config["opset"],
            dynamic=False,
            simplify=False,
            half=False,
            batch=1,
            device="cpu",
        )
    )
    quant_pre_process(str(exported), str(path), skip_optimization=True)
    onnx.checker.check_model(str(path))
    write_json(
        directory / "weights.json",
        {
            "source": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
            "sha256": sha256_file(weights),
            "license": "upstream Ultralytics AGPL-3.0",
        },
    )
    return path


def export_fp16(source: Path, directory: Path) -> Path:
    target = directory / "yolov8n_fp16.onnx"
    if not target.exists():
        graph = float16.convert_float_to_float16(onnx.load(source), keep_io_types=True)
        onnx.save(graph, target)
        onnx.checker.check_model(str(target))
    return target


def export_int8(
    source: Path, directory: Path, paths: list, config: dict, exclude_detect_head: bool = False
) -> Path:
    suffix = "int8_head_excluded" if exclude_detect_head else "int8"
    target = directory / f"yolov8n_{suffix}.onnx"
    if target.exists():
        return target
    graph = onnx.load(source)
    excluded = []
    if exclude_detect_head:
        excluded = [node.name for node in graph.graph.node if "/model.22/" in node.name]
        if not excluded:
            raise ValueError("Could not identify YOLOv8n Detect head; refuse silent exclusion")
    session = create_session(source, config["ort_threads"])
    input_name = session.get_inputs()[0].name
    del session
    reader = ImageReader(paths, input_name, config["image_size"])
    quantize_static(
        str(source),
        str(target),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=excluded,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    onnx.checker.check_model(str(target))
    write_json(
        directory / f"{suffix}_quantization.json",
        {
            "format": "static QDQ S8S8",
            "method": "MinMax",
            "per_channel": True,
            "calibration_images": len(paths),
            "quantized_op_types": ["Conv"],
            "detect_head_excluded": exclude_detect_head,
            "excluded_nodes": excluded,
            "model_sha256": sha256_file(target),
        },
    )
    return target


def graph_inventory(path: Path) -> dict:
    graph = onnx.load(path)
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "operators": dict(Counter(node.op_type for node in graph.graph.node)),
        "initializer_types": dict(
            Counter(
                onnx.TensorProto.DataType.Name(item.data_type) for item in graph.graph.initializer
            )
        ),
    }


def inspect_execution(path: Path, directory: Path, config: dict) -> dict:
    optimized = directory / (path.stem + "_cpu_optimized.onnx")
    session = create_session(path, config["ort_threads"], optimized)
    result = {
        "providers": session.get_providers(),
        "source_graph": graph_inventory(path),
        "optimized_cpu_graph": graph_inventory(optimized),
    }
    del session
    if "fp16" in path.stem:
        result["precision_note"] = (
            "FP16-weight/storage graph with FP32 external I/O. CPU execution may promote "
            "FP16 ops to FP32; optimized graph inventory is recorded. Not native FP16 latency."
        )
    # A JSON roundtrip ensures exported metadata contains no numpy scalar types.
    return json.loads(json.dumps(result))
