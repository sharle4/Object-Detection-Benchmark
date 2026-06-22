"""
YOLO model registry + loading utilities.

The YOLO_MODELS dict is the single source of truth for the P2 sweep scope.
Ultralytics auto-downloads weights from its release on first use.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from ultralytics import YOLO
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "ultralytics is required. Install with `pip install ultralytics`."
    ) from e


# P2 scope — 11 YOLO configs covering v5 / v8 / v9 / v10 / v11
YOLO_MODELS: dict[str, dict] = {
    "yolov5m":  {"weights": "yolov5mu.pt", "approx_params_M": 21},
    "yolov5l":  {"weights": "yolov5lu.pt", "approx_params_M": 46},
    "yolov8m":  {"weights": "yolov8m.pt",  "approx_params_M": 26},
    "yolov8l":  {"weights": "yolov8l.pt",  "approx_params_M": 44},
    "yolov8x":  {"weights": "yolov8x.pt",  "approx_params_M": 68},
    "yolov9c":  {"weights": "yolov9c.pt",  "approx_params_M": 25},
    "yolov9e":  {"weights": "yolov9e.pt",  "approx_params_M": 58},
    "yolov10m": {"weights": "yolov10m.pt", "approx_params_M": 15},
    "yolov10x": {"weights": "yolov10x.pt", "approx_params_M": 29},
    "yolo11m":  {"weights": "yolo11m.pt",  "approx_params_M": 20},
    "yolo11x":  {"weights": "yolo11x.pt",  "approx_params_M": 57},
}


def load_yolo_torch(weights: str, device: str = "cuda") -> tuple[YOLO, nn.Module]:
    """
    Load a YOLO checkpoint through Ultralytics and expose the raw nn.Module
    so the benchmark loop measures the pure forward pass (no pre/post-processing).

    Returns:
        (ultralytics_wrapper, raw_torch_module)
    """
    model = YOLO(weights)
    raw = model.model.to(device).eval()
    return model, raw


def cast_model(raw_model: nn.Module, precision: str) -> nn.Module:
    """Cast a torch model to fp16 / fp32. INT8 is handled separately via TensorRT."""
    if precision == "fp16":
        return raw_model.half()
    if precision == "fp32":
        return raw_model.float()
    raise ValueError(f"Unsupported precision for torch: {precision!r}")


def count_parameters(model: nn.Module) -> float:
    """Total parameter count in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def get_torch_dtype(precision: str) -> torch.dtype:
    """Map precision string to torch dtype."""
    return {"fp16": torch.float16, "fp32": torch.float32}[precision]
