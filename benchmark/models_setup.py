"""Hugging Face-only model registry and profiling hook injection.

This build intentionally removes all MMDetection/MMCV/OpenMMLab models so it
can run cleanly on Google Colab T4 without compiling mmcv.  The public model
set is the Hugging Face RT-DETR family used for the P6 HF-only run:
RT-DETR R18, R50 and R101.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.profiler import record_function
from torch.utils.hooks import RemovableHandle

from benchmark.dataset import ImageSample

# COCO 80-class contiguous ids -> official COCO category ids.
COCO_CONTIGUOUS_TO_CATEGORY_ID: List[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]
COCO_CATEGORY_ID_SET = set(COCO_CONTIGUOUS_TO_CATEGORY_ID)


def map_label_to_coco_category(label: int) -> int:
    """Map common HF detection labels to official COCO category ids."""
    label_int = int(label)
    if 0 <= label_int < len(COCO_CONTIGUOUS_TO_CATEGORY_ID):
        return COCO_CONTIGUOUS_TO_CATEGORY_ID[label_int]
    if label_int in COCO_CATEGORY_ID_SET:
        return label_int
    return label_int


def _to_device_tree(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device=device, non_blocking=True)

    if isinstance(obj, dict):
        return {k: _to_device_tree(v, device) for k, v in obj.items()}

    if hasattr(obj, "items") and callable(getattr(obj, "items")):
        return {k: _to_device_tree(v, device) for k, v in obj.items()}

    if isinstance(obj, tuple):
        return tuple(_to_device_tree(v, device) for v in obj)

    if isinstance(obj, list):
        return [_to_device_tree(v, device) for v in obj]

    return obj

def _canonical_device(device: torch.device) -> torch.device:
    """Normalize cuda -> cuda:<current_device> so device comparisons are stable."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device

def _assert_payload_on_device(payload: Any, device: torch.device, prefix: str = "payload") -> None:
    """Fail before forward if any tensor is on the wrong device.

    torch.device("cuda") and torch.device("cuda:0") are not always equal in
    direct comparisons. For Colab T4, normalize the expected device first so
    tensors on cuda:0 correctly satisfy an expected cuda device.
    """
    expected = _canonical_device(device)

    if torch.is_tensor(payload):
        actual = _canonical_device(payload.device)
        if actual != expected:
            raise RuntimeError(f"{prefix} is on {payload.device}, expected {expected}")
        return

    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_payload_on_device(value, expected, f"{prefix}.{key}")
        return

    if isinstance(payload, (list, tuple)):
        for idx, value in enumerate(payload):
            _assert_payload_on_device(value, expected, f"{prefix}[{idx}]")

@dataclass(frozen=True)
class HookTarget:
    label: str
    candidates: Tuple[str, ...]
    optional: bool = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    short_name: str
    family: str
    paradigm: str
    checkpoint: str
    has_nms: bool
    postprocess_included: bool
    hook_targets: Tuple[HookTarget, ...]
    op_roots: Tuple[str, ...] = ("model.backbone", "model.encoder", "model.decoder")


@dataclass
class PreparedInputs:
    payload: Any
    sample: ImageSample
    target_size_hw: Tuple[int, int]


@dataclass
class DetectionModelWrapper:
    spec: ModelSpec
    model: nn.Module
    device: torch.device
    processor: Any = None
    prepare_inputs_fn: Optional[Callable[[ImageSample], PreparedInputs]] = None
    run_fn: Optional[Callable[[PreparedInputs], Any]] = None
    output_to_coco_fn: Optional[Callable[[Any, ImageSample], List[Dict[str, Any]]]] = None
    submodule_labels: List[str] = field(default_factory=list)
    hook_handles: List[RemovableHandle] = field(default_factory=list)
    missing_hook_labels: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def short_name(self) -> str:
        return self.spec.short_name

    @property
    def checkpoint(self) -> str:
        return self.spec.checkpoint

    def prepare_inputs(self, sample: ImageSample) -> PreparedInputs:
        if self.prepare_inputs_fn is None:
            return PreparedInputs(sample.images_list, sample, sample.original_size_hw)
        return self.prepare_inputs_fn(sample)

    def run(self, prepared_inputs: PreparedInputs) -> Any:
        if self.run_fn is None:
            return self.model(prepared_inputs.payload)
        return self.run_fn(prepared_inputs)

    def output_to_coco(self, output: Any, sample: ImageSample) -> List[Dict[str, Any]]:
        if self.output_to_coco_fn is None:
            return []
        return self.output_to_coco_fn(output, sample)

    def cleanup(self) -> None:
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        try:
            del self.model
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _make_pre_hook(label: str) -> Callable[[nn.Module, Any], None]:
    def hook(module: nn.Module, inputs: Any) -> None:
        module._dsai_profiler_ctx = record_function(label)
        module._dsai_profiler_ctx.__enter__()
    return hook


def _post_hook(module: nn.Module, inputs: Any, output: Any) -> None:
    ctx = getattr(module, "_dsai_profiler_ctx", None)
    if ctx is not None:
        ctx.__exit__(None, None, None)
        delattr(module, "_dsai_profiler_ctx")


def _walk_getattr(obj: Any, dotted: str) -> Optional[nn.Module]:
    node = obj
    try:
        for part in dotted.split("."):
            node = getattr(node, part)
        return node if isinstance(node, nn.Module) else None
    except Exception:
        return None


def _resolve_target_module(model: nn.Module, candidates: Sequence[str]) -> Optional[nn.Module]:
    for cand in candidates:
        direct = _walk_getattr(model, cand)
        if direct is not None:
            return direct
    lowered = [c.lower() for c in candidates]
    for name, module in model.named_modules():
        lname = name.lower()
        if any(c in lname for c in lowered):
            return module
    return None


def inject_hooks_from_spec(
    model: nn.Module,
    hook_targets: Sequence[HookTarget],
) -> Tuple[List[RemovableHandle], List[str], List[str]]:
    handles: List[RemovableHandle] = []
    labels: List[str] = []
    missing: List[str] = []
    for target in hook_targets:
        submodule = _resolve_target_module(model, target.candidates)
        if submodule is None:
            if target.optional:
                missing.append(target.label)
                continue
            raise AttributeError(
                f"Could not resolve profiling target {target.label}: {target.candidates}"
            )
        handles.append(submodule.register_forward_pre_hook(_make_pre_hook(target.label)))
        handles.append(submodule.register_forward_hook(_post_hook))
        labels.append(target.label)
    return handles, labels, missing


def attach_submodule_hooks(wrapper: DetectionModelWrapper) -> DetectionModelWrapper:
    handles, labels, missing = inject_hooks_from_spec(wrapper.model, wrapper.spec.hook_targets)
    if wrapper.spec.postprocess_included and "PostProcess" not in labels:
        labels.append("PostProcess")
    wrapper.hook_handles.extend(handles)
    wrapper.submodule_labels = labels
    wrapper.missing_hook_labels = missing
    return wrapper


def _resolve_first_root(model: nn.Module, candidates: Sequence[str]) -> nn.Module:
    for cand in candidates:
        root = _resolve_target_module(model, (cand,))
        if root is not None:
            return root
    return model


def inject_backbone_op_hooks(
    model: nn.Module,
    root_candidates: Sequence[str] = ("model.backbone", "backbone", "model.encoder", "model.decoder"),
) -> Tuple[List[RemovableHandle], List[str]]:
    """Attach operation-level hooks and return handles plus labels."""
    root = _resolve_first_root(model, root_candidates)
    handles: List[RemovableHandle] = []
    labels_seen: Dict[str, None] = {}
    type_to_label: Tuple[Tuple[Type[nn.Module], str], ...] = (
        (nn.Conv2d, "Backbone::Conv2d"),
        (nn.BatchNorm2d, "Backbone::BatchNorm2d"),
        (nn.GroupNorm, "Backbone::GroupNorm"),
        (nn.LayerNorm, "Backbone::LayerNorm"),
        (nn.ReLU, "Backbone::ReLU"),
        (nn.SiLU, "Backbone::SiLU"),
        (nn.GELU, "Backbone::GELU"),
        (nn.Linear, "Backbone::Linear"),
        (nn.MultiheadAttention, "Backbone::MultiheadAttention"),
    )
    for _, submodule in root.named_modules():
        for module_type, label in type_to_label:
            if isinstance(submodule, module_type):
                handles.append(submodule.register_forward_pre_hook(_make_pre_hook(label)))
                handles.append(submodule.register_forward_hook(_post_hook))
                labels_seen[label] = None
                break
    return handles, list(labels_seen.keys())


def _is_amp_fp16(precision: str) -> bool:
    return precision == "amp_fp16"


def _autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and _is_amp_fp16(precision):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _cast_rtdetr_outputs_to_fp32(outputs: Any) -> Any:
    """Keep post-processing numerically stable after AMP forward.

    AMP accelerates the model forward, but for COCO mAP and box decoding it is
    safer to convert logits and boxes back to FP32 before Hugging Face
    post_process_object_detection.
    """
    for attr in ("logits", "pred_logits", "pred_boxes"):
        value = getattr(outputs, attr, None)
        if torch.is_tensor(value) and value.dtype in (torch.float16, torch.bfloat16):
            try:
                setattr(outputs, attr, value.float())
            except Exception:
                pass
    return outputs

def _build_model_on_device(model: nn.Module, device: torch.device, precision: str = "fp32") -> nn.Module:
    model.eval()
    if precision == "fp16":
        model = model.half()
    return model.to(device)

def _clone_static_tree(obj: Any) -> Any:
    """Clone tensors into long-lived static CUDA buffers."""
    if torch.is_tensor(obj):
        return obj.detach().clone()

    if isinstance(obj, dict):
        return {k: _clone_static_tree(v) for k, v in obj.items()}

    if isinstance(obj, tuple):
        return tuple(_clone_static_tree(v) for v in obj)

    if isinstance(obj, list):
        return [_clone_static_tree(v) for v in obj]

    return obj


def _check_same_tensor_tree(static_obj: Any, current_obj: Any, path: str = "payload") -> None:
    """CUDA Graph replay requires the same tensor structure, shapes and dtypes."""
    if torch.is_tensor(static_obj):
        if not torch.is_tensor(current_obj):
            raise RuntimeError(f"{path}: expected tensor, got {type(current_obj)}")
        if static_obj.shape != current_obj.shape:
            raise RuntimeError(
                f"{path}: CUDA Graph input shape changed from "
                f"{tuple(static_obj.shape)} to {tuple(current_obj.shape)}. "
                "Use fixed-size inputs or disable --cuda-graphs."
            )
        if static_obj.dtype != current_obj.dtype:
            raise RuntimeError(
                f"{path}: CUDA Graph input dtype changed from "
                f"{static_obj.dtype} to {current_obj.dtype}."
            )
        if static_obj.device != current_obj.device:
            raise RuntimeError(
                f"{path}: CUDA Graph input device changed from "
                f"{static_obj.device} to {current_obj.device}."
            )
        return

    if isinstance(static_obj, dict):
        if not isinstance(current_obj, dict):
            raise RuntimeError(f"{path}: expected dict, got {type(current_obj)}")
        if set(static_obj.keys()) != set(current_obj.keys()):
            raise RuntimeError(f"{path}: CUDA Graph input keys changed.")
        for key in static_obj:
            _check_same_tensor_tree(static_obj[key], current_obj[key], f"{path}.{key}")
        return

    if isinstance(static_obj, tuple):
        if not isinstance(current_obj, tuple) or len(static_obj) != len(current_obj):
            raise RuntimeError(f"{path}: CUDA Graph tuple structure changed.")
        for i, (a, b) in enumerate(zip(static_obj, current_obj)):
            _check_same_tensor_tree(a, b, f"{path}[{i}]")
        return

    if isinstance(static_obj, list):
        if not isinstance(current_obj, list) or len(static_obj) != len(current_obj):
            raise RuntimeError(f"{path}: CUDA Graph list structure changed.")
        for i, (a, b) in enumerate(zip(static_obj, current_obj)):
            _check_same_tensor_tree(a, b, f"{path}[{i}]")
        return


def _copy_into_static_tree(static_obj: Any, current_obj: Any) -> None:
    """Copy current input tensors into the static buffers used by the graph."""
    if torch.is_tensor(static_obj):
        static_obj.copy_(current_obj, non_blocking=True)
        return

    if isinstance(static_obj, dict):
        for key in static_obj:
            _copy_into_static_tree(static_obj[key], current_obj[key])
        return

    if isinstance(static_obj, tuple):
        for a, b in zip(static_obj, current_obj):
            _copy_into_static_tree(a, b)
        return

    if isinstance(static_obj, list):
        for a, b in zip(static_obj, current_obj):
            _copy_into_static_tree(a, b)
        return


class _CudaGraphForwardRunner:
    """Capture and replay RT-DETR forward pass.

    Only the model forward is captured. PreProcess and PostProcess stay outside
    the graph because they include Python-side logic and dynamic objects.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        precision: str,
        enabled: bool,
        capture_warmup_iters: int = 3,
    ) -> None:
        self.model = model
        self.device = device
        self.precision = precision
        self.enabled = bool(enabled and device.type == "cuda")
        self.capture_warmup_iters = capture_warmup_iters

        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.static_payload: Any = None
        self.static_outputs: Any = None

    def _forward(self, payload: Any) -> Any:
        with _autocast_context(self.device, self.precision):
            return self.model(**payload)

    def _capture(self, payload: Any) -> None:
        self.static_payload = _clone_static_tree(payload)

        # Warm up on a side stream before capture. This avoids including one-time
        # setup costs in the captured graph.
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(warmup_stream):
            for _ in range(self.capture_warmup_iters):
                self.static_outputs = self._forward(self.static_payload)

        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(self.graph):
            self.static_outputs = self._forward(self.static_payload)

        torch.cuda.synchronize(self.device)
        print("[cuda-graphs] Captured RT-DETR forward graph.")

    def __call__(self, payload: Any) -> Any:
        if not self.enabled:
            return self._forward(payload)

        if self.graph is None:
            self._capture(payload)

        _check_same_tensor_tree(self.static_payload, payload)
        _copy_into_static_tree(self.static_payload, payload)

        assert self.graph is not None
        self.graph.replay()

        return self.static_outputs


def _make_rtdetr_builder(model_id: str, short_name: str, display_name: str) -> Callable[[torch.device, str, bool], DetectionModelWrapper]:
    def builder(device: torch.device, precision: str = "fp32", cuda_graphs: bool = False) -> DetectionModelWrapper:
        try:
            from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
        except Exception as exc:
            raise ImportError(
                "RT-DETR requires transformers. Install with `pip install transformers accelerate`."
            ) from exc

        processor = RTDetrImageProcessor.from_pretrained(model_id)
        model = RTDetrForObjectDetection.from_pretrained(model_id)
        model = _build_model_on_device(model, device, precision=precision)
        graph_forward = _CudaGraphForwardRunner(
            model=model,
            device=device,
            precision=precision,
            enabled=cuda_graphs,
        )
        spec = ModelSpec(
            name=display_name,
            short_name=short_name,
            family="RT-DETR-HF",
            paradigm="transformer",
            checkpoint=model_id,
            has_nms=False,
            postprocess_included=True,
            hook_targets=(
                HookTarget("Backbone", ("model.backbone", "backbone"), optional=True),
                HookTarget("Encoder", ("model.encoder", "encoder", "transformer.encoder"), optional=True),
                HookTarget("Decoder", ("model.decoder", "decoder", "transformer.decoder"), optional=True),
                HookTarget("Head", ("class_embed", "bbox_embed", "model.class_embed", "model.bbox_embed"), optional=True),
            ),
            op_roots=("model.backbone", "backbone", "model.encoder", "model.decoder"),
        )

        def prepare(sample: ImageSample) -> PreparedInputs:
            with record_function("PreProcess"):
                raw_inputs = processor(images=sample.pil_image, return_tensors="pt")
                inputs = _to_device_tree(raw_inputs, device)

            _assert_payload_on_device(inputs, device, "RTDETR processor output")
            return PreparedInputs(inputs, sample, sample.original_size_hw)

        def run(prepared: PreparedInputs) -> Any:
            with record_function("Forward"):
                with _autocast_context(device, precision):
                    if precision == "amp_fp16":
                        outputs = graph_forward(prepared.payload)


            if precision == "amp_fp16":
                outputs = _cast_rtdetr_outputs_to_fp32(outputs)

            with record_function("PostProcess"):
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
            model=model,
            device=device,
            processor=processor,
            prepare_inputs_fn=prepare,
            run_fn=run,
            output_to_coco_fn=to_coco,
        )
        return attach_submodule_hooks(wrapper)

    return builder


class _DummyTinyDetector(nn.Module):
    """Internal smoke-test model; never part of public HF results."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
        )
        self.encoder = nn.Sequential(nn.Conv2d(4, 4, kernel_size=1), nn.ReLU())
        self.decoder = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        self.head = nn.Linear(4, 4)

    def forward(self, images: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = images[0].unsqueeze(0)
        x = self.backbone(x)
        x = self.encoder(x)
        x = self.decoder(x)
        logits = self.head(x)
        return {"logits": logits}


def build_dummy_tiny(device: torch.device, precision: str = "fp32", cuda_graphs: bool = False) -> DetectionModelWrapper:
    model = _build_model_on_device(_DummyTinyDetector(), device, precision=precision)
    spec = ModelSpec(
        name="Dummy Tiny Detector (dry-run only)",
        short_name="dummy_tiny",
        family="dry-run",
        paradigm="cnn",
        checkpoint="none-dry-run",
        has_nms=False,
        postprocess_included=True,
        hook_targets=(
            HookTarget("Backbone", ("backbone",), optional=False),
            HookTarget("Encoder", ("encoder",), optional=False),
            HookTarget("Decoder", ("decoder",), optional=False),
            HookTarget("Head", ("head",), optional=False),
        ),
        op_roots=("backbone", "encoder", "decoder"),
    )

    def prepare(sample: ImageSample) -> PreparedInputs:
        return PreparedInputs(sample.images_list, sample, sample.original_size_hw)

    def run(prepared: PreparedInputs) -> Any:
        out = model(prepared.payload)
        with record_function("PostProcess"):
            return out

    def to_coco(output: Any, sample: ImageSample) -> List[Dict[str, Any]]:
        return [{"image_id": int(sample.image_id), "category_id": 1, "bbox": [1.0, 1.0, 10.0, 10.0], "score": 0.01}]

    wrapper = DetectionModelWrapper(
        spec=spec,
        model=model,
        device=device,
        prepare_inputs_fn=prepare,
        run_fn=run,
        output_to_coco_fn=to_coco,
    )
    return attach_submodule_hooks(wrapper)


HF_RTDETR_MODELS: List[str] = ["rtdetr_hf_r18", "rtdetr_hf_r50", "rtdetr_hf_r101"]

MODEL_REGISTRY: Dict[str, Callable[[torch.device, str, bool], DetectionModelWrapper]] = {
    "rtdetr_hf_r18": _make_rtdetr_builder("PekingU/rtdetr_r18vd", "rtdetr_hf_r18", "RT-DETR (HF, R18)"),
    "rtdetr_hf_r50": _make_rtdetr_builder("PekingU/rtdetr_r50vd", "rtdetr_hf_r50", "RT-DETR (HF, R50)"),
    "rtdetr_hf_r101": _make_rtdetr_builder("PekingU/rtdetr_r101vd", "rtdetr_hf_r101", "RT-DETR (HF, R101)"),
    "dummy_tiny": build_dummy_tiny,
}

MODEL_GROUPS: Dict[str, List[str]] = {
    "p6": HF_RTDETR_MODELS,
    "p6_hf": HF_RTDETR_MODELS,
    "hf": HF_RTDETR_MODELS,
    "smoke": ["dummy_tiny"],
}


def get_all_model_names(include_internal: bool = False) -> List[str]:
    names = sorted(MODEL_REGISTRY.keys())
    if not include_internal:
        names = [x for x in names if not x.startswith("dummy_")]
    return names


def resolve_model_list(models_arg: str, allow_internal: bool = False) -> List[str]:
    key = models_arg.strip().lower()
    if key in MODEL_GROUPS:
        names = MODEL_GROUPS[key]
    elif key == "all":
        names = get_all_model_names(include_internal=allow_internal)
    else:
        names = [x.strip() for x in models_arg.split(",") if x.strip()]
    valid = set(get_all_model_names(include_internal=allow_internal))
    unknown = [x for x in names if x not in valid]
    if unknown:
        raise ValueError(f"Unknown models {unknown}. Valid: {sorted(valid)}; groups: {sorted(MODEL_GROUPS)}")
    return names


def build_model(name: str, device: torch.device, precision: str = "fp32", cuda_graphs: bool = False) -> DetectionModelWrapper:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name}. Valid: {get_all_model_names(include_internal=True)}")
    return MODEL_REGISTRY[name](device, precision, cuda_graphs)
