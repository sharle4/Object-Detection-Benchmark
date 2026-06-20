"""ONNX Runtime + TensorRT Execution Provider wrappers for RT-DETR.

This module plugs the exported RT-DETR ONNX graphs into the same DSAI
benchmark protocol used by the PyTorch Hugging Face baseline:
COCO val2017 subset, batch size 1, 50 warmup iterations, 1000 timed
iterations and the same Hugging Face RTDetrImageProcessor post-processing.
"""

from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.profiler import record_function

ImageSample = import_module("utils.rt-detr.dataset").ImageSample
_models_setup = import_module("models.rt-detr.models_setup")
DetectionModelWrapper = _models_setup.DetectionModelWrapper
HookTarget = _models_setup.HookTarget
ModelSpec = _models_setup.ModelSpec
PreparedInputs = _models_setup.PreparedInputs
map_label_to_coco_category = _models_setup.map_label_to_coco_category

MODEL_IDS: Dict[str, str] = {
    "r18": "PekingU/rtdetr_r18vd",
    "r50": "PekingU/rtdetr_r50vd",
    "r101": "PekingU/rtdetr_r101vd",
}


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _onnx_path(model_key: str) -> Path:
    onnx_dir = Path(os.environ.get("DSAI_ORT_TRT_ONNX_DIR", "./output/rt-detr/onnx_models"))
    return onnx_dir / f"rtdetr_{model_key}.onnx"


def _cache_dir(model_key: str, precision_tag: str) -> Path:
    base = Path(os.environ.get("DSAI_ORT_TRT_CACHE_DIR", "./output/rt-detr/ort_trt_cache"))
    return base / model_key / precision_tag


class RTDetrOnnxExportWrapper(nn.Module):
    """Return only tensors needed by the ORT runtime wrapper."""

    def __init__(self, model: nn.Module, use_pixel_mask: bool) -> None:
        super().__init__()
        self.model = model
        self.use_pixel_mask = use_pixel_mask

    def forward(self, pixel_values: torch.Tensor, pixel_mask: Optional[torch.Tensor] = None):
        kwargs: Dict[str, torch.Tensor] = {"pixel_values": pixel_values}
        if self.use_pixel_mask and pixel_mask is not None:
            kwargs["pixel_mask"] = pixel_mask
        outputs = self.model(**kwargs)
        return outputs.logits, outputs.pred_boxes


def export_rtdetr_to_onnx(model_key: str, output_path: Path, image_size: int = 640, opset: int = 18) -> Path:
    """Export a Hugging Face RT-DETR checkpoint to ONNX if needed."""
    try:
        import onnx
        from PIL import Image
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    except Exception as exc:
        raise ImportError(
            "ONNX export requires onnx, Pillow and transformers. Install with: "
            "pip install onnx onnxruntime-gpu transformers"
        ) from exc

    if model_key not in MODEL_IDS:
        raise ValueError(f"Unknown RT-DETR key {model_key}. Valid: {sorted(MODEL_IDS)}")

    model_id = MODEL_IDS[model_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ort-trt/export] model={model_id}")
    print(f"[ort-trt/export] output={output_path}")
    print(f"[ort-trt/export] device={device}")

    processor = RTDetrImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(model_id).eval().to(device)

    dummy_image = Image.new("RGB", (image_size, image_size), color=(127, 127, 127))
    raw_inputs = processor(images=dummy_image, return_tensors="pt")
    tensor_inputs = {
        key: value.to(device)
        for key, value in raw_inputs.items()
        if torch.is_tensor(value)
    }
    input_names = list(tensor_inputs.keys())
    input_tuple = tuple(tensor_inputs[name] for name in input_names)

    wrapper = RTDetrOnnxExportWrapper(
        model=model,
        use_pixel_mask=("pixel_mask" in input_names),
    ).eval().to(device)

    export_kwargs = dict(
        model=wrapper,
        args=input_tuple,
        f=str(output_path),
        input_names=input_names,
        output_names=["logits", "pred_boxes"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    try:
        print("[ort-trt/export] trying torch.onnx.export with dynamo=True")
        torch.onnx.export(**export_kwargs, dynamo=True)
    except Exception as exc:
        print("[ort-trt/export] dynamo=True failed; retrying with dynamo=False")
        print(f"[ort-trt/export] reason: {exc}")
        torch.onnx.export(**export_kwargs, dynamo=False)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("[ort-trt/export] ONNX checker passed")
    return output_path


def _ensure_onnx_model(model_key: str) -> Path:
    path = _onnx_path(model_key)
    auto_export = _env_bool("DSAI_ORT_TRT_AUTO_EXPORT", True)
    if path.exists():
        return path
    if not auto_export:
        raise FileNotFoundError(
            f"Missing ONNX model: {path}. Export it first or set DSAI_ORT_TRT_AUTO_EXPORT=1."
        )
    image_size = _env_int("DSAI_ORT_TRT_IMAGE_SIZE", 640)
    opset = _env_int("DSAI_ORT_TRT_OPSET", 18)
    return export_rtdetr_to_onnx(model_key, path, image_size=image_size, opset=opset)


def _build_ort_session(onnx_path: Path, cache_dir: Path, fp16: bool, device_id: int = 0):
    try:
        import onnxruntime as ort
    except Exception as exc:
        raise ImportError(
            "ONNX Runtime GPU is required for the TensorRT Execution Provider. "
            "Install with: pip install onnxruntime-gpu"
        ) from exc

    available = ort.get_available_providers()
    if "TensorrtExecutionProvider" not in available:
        raise RuntimeError(
            "This onnxruntime build cannot see TensorrtExecutionProvider. "
            f"Available providers: {available}. Install a GPU ORT package with TensorRT support "
            "and make sure TensorRT libraries are available on LD_LIBRARY_PATH."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    engine_cache = cache_dir / "engines"
    timing_cache = cache_dir / "timing"
    engine_cache.mkdir(parents=True, exist_ok=True)
    timing_cache.mkdir(parents=True, exist_ok=True)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    trt_options = {
        "device_id": device_id,
        "trt_fp16_enable": bool(fp16),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(engine_cache),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(timing_cache),
        "trt_max_workspace_size": int(os.environ.get("DSAI_ORT_TRT_WORKSPACE_BYTES", str(4 * 1024 * 1024 * 1024))),
        "trt_builder_optimization_level": int(os.environ.get("DSAI_ORT_TRT_BUILDER_OPT_LEVEL", "3")),
        "trt_dump_subgraphs": _env_bool("DSAI_ORT_TRT_DUMP_SUBGRAPHS", False),
    }

    providers = [
        ("TensorrtExecutionProvider", trt_options),
        ("CUDAExecutionProvider", {"device_id": device_id}),
        "CPUExecutionProvider",
    ]

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=providers,
    )
    active = session.get_providers()
    print("[ort-trt] active providers:", active)
    if "TensorrtExecutionProvider" not in active:
        raise RuntimeError(
            "TensorRTExecutionProvider was requested but is not active. "
            f"Active providers: {active}"
        )
    return session, trt_options, active


def build_ort_trt_rtdetr(model_key: str, device: torch.device, precision: str = "fp32") -> DetectionModelWrapper:
    """Build an ORT+TRT DetectionModelWrapper for benchmark.benchmark."""
    try:
        from transformers import RTDetrImageProcessor
    except Exception as exc:
        raise ImportError("RT-DETR post-processing requires transformers.") from exc

    if model_key not in MODEL_IDS:
        raise ValueError(f"Unknown RT-DETR key {model_key}. Valid: {sorted(MODEL_IDS)}")
    if device.type != "cuda":
        raise RuntimeError("ONNX Runtime TensorRT EP benchmark must run on CUDA/T4.")
    if precision not in {"fp32", "fp16"}:
        raise ValueError("ORT TensorRT runtime supports --precision fp32 or --precision fp16.")

    model_id = MODEL_IDS[model_key]
    precision_tag = "fp16" if precision == "fp16" else "fp32"
    fp16 = precision == "fp16"
    onnx_path = _ensure_onnx_model(model_key)
    cache_dir = _cache_dir(model_key, precision_tag)
    session, trt_options, active_providers = _build_ort_session(
        onnx_path=onnx_path,
        cache_dir=cache_dir,
        fp16=fp16,
        device_id=device.index or 0,
    )
    processor = RTDetrImageProcessor.from_pretrained(model_id)

    short_name = f"rtdetr_ort_trt_{model_key}_{precision_tag}"
    display = f"RT-DETR ORT+TensorRT ({model_key.upper()}, {precision_tag.upper()})"

    spec = ModelSpec(
        name=display,
        short_name=short_name,
        family="RT-DETR-ORT-TRT",
        paradigm="transformer-deployment",
        checkpoint=model_id,
        has_nms=False,
        postprocess_included=True,
        hook_targets=(HookTarget("PostProcess", ("__not_applicable__",), optional=True),),
        op_roots=(),
    )

    input_names = [inp.name for inp in session.get_inputs()]

    def prepare(sample: ImageSample) -> PreparedInputs:
        with record_function("PreProcess"):
            raw = processor(images=sample.pil_image, return_tensors="pt")
            ort_inputs: Dict[str, np.ndarray] = {}
            for name in input_names:
                if name not in raw:
                    raise KeyError(
                        f"ONNX model expects input {name!r}, but processor returned {list(raw.keys())}"
                    )
                value = raw[name]
                if not torch.is_tensor(value):
                    raise TypeError(f"Processor output {name} is not a tensor")
                ort_inputs[name] = np.ascontiguousarray(value.cpu().numpy())
        return PreparedInputs(ort_inputs, sample, sample.original_size_hw)

    def _raw_to_hf_outputs(outputs_np: List[np.ndarray]) -> Any:
        logits_np, boxes_np = outputs_np
        return SimpleNamespace(
            logits=torch.from_numpy(logits_np).to(device=device, non_blocking=True),
            pred_boxes=torch.from_numpy(boxes_np).to(device=device, non_blocking=True),
        )

    def run(prepared: PreparedInputs) -> Any:
        with record_function("Forward"):
            outputs_np = session.run(None, prepared.payload)
        with record_function("PostProcess"):
            outputs = _raw_to_hf_outputs(outputs_np)
            target_sizes = torch.tensor([prepared.target_size_hw], device=device)
            return processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=0.001,
            )

    def to_coco(output: Any, sample: ImageSample) -> List[Dict[str, Any]]:
        if not output:
            return []
        pred = output[0]
        rows: List[Dict[str, Any]] = []
        boxes = pred.get("boxes", [])
        scores = pred.get("scores", [])
        labels = pred.get("labels", [])
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = [float(v) for v in box.detach().cpu().tolist()]
            rows.append(
                {
                    "image_id": int(sample.image_id),
                    "category_id": map_label_to_coco_category(int(label.detach().cpu().item())),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(score.detach().cpu().item()),
                }
            )
        return rows

    wrapper = DetectionModelWrapper(
        spec=spec,
        model=nn.Identity(),
        device=device,
        processor=processor,
        prepare_inputs_fn=prepare,
        run_fn=run,
        output_to_coco_fn=to_coco,
        submodule_labels=["Forward", "PostProcess"],
        missing_hook_labels=["Backbone", "Encoder", "Decoder", "Head"],
    )
    # Attach deployment metadata for config/summary writing.
    wrapper.ort_session = session  # type: ignore[attr-defined]
    wrapper.onnx_path = str(onnx_path)  # type: ignore[attr-defined]
    wrapper.ort_cache_dir = str(cache_dir)  # type: ignore[attr-defined]
    wrapper.ort_providers = active_providers  # type: ignore[attr-defined]
    wrapper.ort_trt_options = trt_options  # type: ignore[attr-defined]
    return wrapper
