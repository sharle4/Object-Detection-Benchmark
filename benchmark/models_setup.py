"""
models_setup.py - Model construction, wrappers, and hook injection.

This version contains the P6 detector set:
- RT-DETR R18/R50/R101 from Hugging Face
- Grounding DINO tiny from Hugging Face

The older Faster R-CNN builder is kept as a compatibility/sanity baseline.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.hooks import RemovableHandle
from torchvision import transforms as T

# Hugging Face
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    RTDetrForObjectDetection,
    RTDetrImageProcessor,
)


with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    import torchvision.models.detection as det_models


COCO_GROUNDING_PROMPT = (
    "person. bicycle. car. motorcycle. airplane. bus. train. truck. boat. "
    "traffic light. fire hydrant. stop sign. parking meter. bench. bird. cat. "
    "dog. horse. sheep. cow. elephant. bear. zebra. giraffe. backpack. "
    "umbrella. handbag. tie. suitcase. frisbee. skis. snowboard. sports ball. "
    "kite. baseball bat. baseball glove. skateboard. surfboard. tennis racket. "
    "bottle. wine glass. cup. fork. knife. spoon. bowl. banana. apple. "
    "sandwich. orange. broccoli. carrot. hot dog. pizza. donut. cake. chair. "
    "couch. potted plant. bed. dining table. toilet. tv. laptop. mouse. remote. "
    "keyboard. cell phone. microwave. oven. toaster. sink. refrigerator. book. "
    "clock. vase. scissors. teddy bear. hair drier. toothbrush."
)



def _to_device_tree(obj: Any, device: torch.device) -> Any:
    """Move tensors / Hugging Face BatchFeature objects to the target device."""
    if torch.is_tensor(obj):
        return obj.to(device)

    # Handles transformers.BatchFeature / BatchEncoding returned by processors.
    to_method = getattr(obj, "to", None)
    if callable(to_method):
        try:
            return to_method(device)
        except Exception:
            pass

    if hasattr(obj, "items"):
        return {k: _to_device_tree(v, device) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device_tree(v, device) for v in obj)

    return obj


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    return T.ToPILImage()(image_tensor.detach().cpu())


def _tensor_to_numpy_hwc(image_tensor: torch.Tensor) -> np.ndarray:
    arr = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


# =============================================================================
# Data structures
# =============================================================================

@dataclass(frozen=True)
class HookTarget:
    label: str
    candidates: Tuple[str, ...]
    optional: bool = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    short_name: str
    paradigm: str
    has_mask_head: bool
    hook_targets: Tuple[HookTarget, ...]


@dataclass
class DetectionModelWrapper:
    name: str
    short_name: str
    model: nn.Module
    paradigm: str
    has_mask_head: bool = False
    submodule_labels: List[str] = field(default_factory=list)
    hook_handles: List[RemovableHandle] = field(default_factory=list)
    prepare_inputs_fn: Optional[Callable[[List[torch.Tensor]], Any]] = None
    run_fn: Optional[Callable[[Any], Any]] = None

    def prepare_inputs(self, image: List[torch.Tensor]) -> Any:
        if self.prepare_inputs_fn is None:
            return image
        return self.prepare_inputs_fn(image)

    def run(self, prepared_inputs: Any) -> Any:
        if self.run_fn is None:
            return self.model(prepared_inputs)
        return self.run_fn(prepared_inputs)

    def cleanup(self) -> None:
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# Generic hook injection
# =============================================================================

def _make_pre_hook(label: str) -> Callable:
    def hook(module: nn.Module, input: Any) -> None:
        module._profiler_ctx = torch.profiler.record_function(label)
        module._profiler_ctx.__enter__()
    return hook


def _post_hook(module: nn.Module, input: Any, output: Any) -> None:
    if hasattr(module, "_profiler_ctx"):
        module._profiler_ctx.__exit__(None, None, None)
        del module._profiler_ctx


def _resolve_target_module(model: nn.Module, candidates: Sequence[str]) -> nn.Module:
    for cand in candidates:
        if "." in cand:
            try:
                node: nn.Module = model
                for part in cand.split("."):
                    node = getattr(node, part)
                if isinstance(node, nn.Module):
                    return node
            except Exception:
                pass
        else:
            if hasattr(model, cand):
                node = getattr(model, cand)
                if isinstance(node, nn.Module):
                    return node

    lowered = [c.lower() for c in candidates]
    for name, module in model.named_modules():
        lname = name.lower()
        if any(c in lname for c in lowered):
            return module

    raise AttributeError(f"Could not resolve any target among: {candidates}")


def inject_hooks_from_spec(
    model: nn.Module,
    hook_targets: Sequence[HookTarget],
) -> Tuple[List[RemovableHandle], List[str]]:
    handles: List[RemovableHandle] = []
    labels: List[str] = []

    for target in hook_targets:
        try:
            submodule = _resolve_target_module(model, target.candidates)
        except AttributeError:
            if target.optional:
                print(f"[hooks] Optional target not found, skipping: {target.label}")
                continue
            raise

        h_pre = submodule.register_forward_pre_hook(_make_pre_hook(target.label))
        h_post = submodule.register_forward_hook(_post_hook)
        handles.extend([h_pre, h_post])
        labels.append(target.label)

    return handles, labels


def inject_submodule_hooks(
    model: nn.Module,
    has_mask_head: bool = False,
) -> Tuple[List[RemovableHandle], List[str]]:
    if hasattr(model, "_benchmark_spec"):
        spec: ModelSpec = model._benchmark_spec
        return inject_hooks_from_spec(model, spec.hook_targets)

    hook_targets = [
        HookTarget("Backbone", ("backbone.body",)),
        HookTarget("FPN", ("backbone.fpn",)),
        HookTarget("RPN", ("rpn",)),
        HookTarget("RoI-Heads", ("roi_heads",)),
    ]
    if has_mask_head:
        hook_targets += [
            HookTarget("Mask-Head", ("roi_heads.mask_head",)),
            HookTarget("Mask-Predictor", ("roi_heads.mask_predictor",)),
        ]
    return inject_hooks_from_spec(model, hook_targets)


def inject_backbone_op_hooks(model: nn.Module) -> Tuple[List[RemovableHandle], List[str]]:
    root_candidates = getattr(
        model,
        "_benchmark_op_root",
        ("backbone", "backbone.body", "model.backbone", "encoder", "decoder"),
    )
    root = _resolve_target_module(model, root_candidates)

    handles: List[RemovableHandle] = []
    labels_seen: Dict[str, None] = {}

    type_to_label: Dict[Type[nn.Module], str] = {
        nn.Conv2d: "Conv2d",
        nn.BatchNorm2d: "BatchNorm2d",
        nn.ReLU: "ReLU",
        nn.SiLU: "SiLU",
        nn.GELU: "GELU",
        nn.LayerNorm: "LayerNorm",
        nn.Linear: "Linear",
        nn.MultiheadAttention: "MultiheadAttention",
    }

    for _, submodule in root.named_modules():
        for module_type, op_name in type_to_label.items():
            if isinstance(submodule, module_type):
                label = f"Backbone::{op_name}"
                h_pre = submodule.register_forward_pre_hook(_make_pre_hook(label))
                h_post = submodule.register_forward_hook(_post_hook)
                handles.extend([h_pre, h_post])
                labels_seen[label] = None
                break

    return handles, sorted(labels_seen.keys())


# =============================================================================
# Common builders
# =============================================================================

def _build_model_on_device(model: nn.Module, device: torch.device) -> nn.Module:
    model = model.to(device)
    model.eval()
    return model


def _attach_spec(model: nn.Module, spec: ModelSpec, op_root: Tuple[str, ...]) -> nn.Module:
    model._benchmark_spec = spec
    model._benchmark_op_root = op_root
    return model


def _hf_rtdetr_spec(short_name: str, display_name: str) -> ModelSpec:
    return ModelSpec(
        name=display_name,
        short_name=short_name,
        paradigm="transformer",
        has_mask_head=False,
        hook_targets=(
            HookTarget("Backbone", ("backbone", "model.backbone")),
            HookTarget("Encoder", ("encoder", "model.encoder", "transformer.encoder"), optional=True),
            HookTarget("Decoder", ("decoder", "model.decoder", "transformer.decoder"), optional=True),
            HookTarget("Head", ("class_embed", "bbox_embed", "bbox_head", "head", "query_head"), optional=True),
            HookTarget("PostProcess", ("post_process", "postprocess", "nms"), optional=True),
        ),
    )


def _build_rtdetr_hf_variant(
    device: torch.device,
    model_id: str,
    short_name: str,
    display_name: str,
) -> DetectionModelWrapper:
    processor = RTDetrImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(model_id)
    model = _build_model_on_device(model, device)

    def prepare_inputs(image: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        pil = _tensor_to_pil(image[0])
        inputs = processor(images=pil, return_tensors="pt")
        return _to_device_tree(inputs, device)

    def run_fn(inputs: Dict[str, torch.Tensor]) -> Any:
        return model(**inputs)

    spec = _hf_rtdetr_spec(short_name=short_name, display_name=display_name)
    model = _attach_spec(model, spec, ("backbone", "model.backbone"))
    handles, labels = inject_submodule_hooks(model, has_mask_head=False)

    return DetectionModelWrapper(
        name=spec.name,
        short_name=spec.short_name,
        model=model,
        paradigm=spec.paradigm,
        has_mask_head=False,
        submodule_labels=labels,
        hook_handles=handles,
        prepare_inputs_fn=prepare_inputs,
        run_fn=run_fn,
    )


# =============================================================================
# Torchvision baseline
# =============================================================================

def build_faster_rcnn_r50(device: torch.device) -> DetectionModelWrapper:
    model = det_models.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    model = _build_model_on_device(model, device)
    spec = ModelSpec(
        name="Faster R-CNN (R50-FPN)",
        short_name="faster_rcnn_r50",
        paradigm="two-stage",
        has_mask_head=False,
        hook_targets=(
            HookTarget("Backbone", ("backbone.body",)),
            HookTarget("FPN", ("backbone.fpn",)),
            HookTarget("RPN", ("rpn",)),
            HookTarget("RoI-Heads", ("roi_heads",)),
        ),
    )
    model = _attach_spec(model, spec, ("backbone.body",))
    handles, labels = inject_submodule_hooks(model, has_mask_head=False)
    return DetectionModelWrapper(
        name=spec.name,
        short_name=spec.short_name,
        model=model,
        paradigm=spec.paradigm,
        has_mask_head=False,
        submodule_labels=labels,
        hook_handles=handles,
    )


# =============================================================================
# P6: RT-DETR variants from Hugging Face
# =============================================================================

def build_rtdetr_hf_r18(device: torch.device) -> DetectionModelWrapper:
    return _build_rtdetr_hf_variant(
        device=device,
        model_id="PekingU/rtdetr_r18vd",
        short_name="rtdetr_hf_r18",
        display_name="RT-DETR (HF, R18)",
    )


def build_rtdetr_hf_r50(device: torch.device) -> DetectionModelWrapper:
    return _build_rtdetr_hf_variant(
        device=device,
        model_id="PekingU/rtdetr_r50vd",
        short_name="rtdetr_hf_r50",
        display_name="RT-DETR (HF, R50)",
    )


def build_rtdetr_hf_r101(device: torch.device) -> DetectionModelWrapper:
    return _build_rtdetr_hf_variant(
        device=device,
        model_id="PekingU/rtdetr_r101vd",
        short_name="rtdetr_hf_r101",
        display_name="RT-DETR (HF, R101)",
    )


# Backward-compatible name used by the previous code.
def build_rtdetr_hf(device: torch.device) -> DetectionModelWrapper:
    return build_rtdetr_hf_r50(device)


# =============================================================================
# Optional: Grounding DINO from Hugging Face
# =============================================================================

def build_grounding_dino_hf(device: torch.device) -> DetectionModelWrapper:
    model_id = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model = _build_model_on_device(model, device)

    def prepare_inputs(image: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        pil = _tensor_to_pil(image[0])
        inputs = processor(images=pil, text=COCO_GROUNDING_PROMPT, return_tensors="pt")
        return _to_device_tree(inputs, device)

    def run_fn(inputs: Dict[str, torch.Tensor]) -> Any:
        return model(**inputs)

    spec = ModelSpec(
        name="Grounding DINO (HF, tiny)",
        short_name="grounding_dino_hf_tiny",
        paradigm="transformer",
        has_mask_head=False,
        hook_targets=(
            HookTarget("Backbone", ("backbone", "model.backbone")),
            HookTarget("Text-Encoder", ("text_encoder", "language_model", "bert"), optional=True),
            HookTarget("Encoder", ("encoder", "transformer.encoder"), optional=True),
            HookTarget("Decoder", ("decoder", "transformer.decoder"), optional=True),
            HookTarget("Head", ("bbox_embed", "class_embed", "head"), optional=True),
            HookTarget("PostProcess", ("post_process", "postprocess", "nms"), optional=True),
        ),
    )
    model = _attach_spec(model, spec, ("backbone", "model.backbone"))
    handles, labels = inject_submodule_hooks(model, has_mask_head=False)

    return DetectionModelWrapper(
        name=spec.name,
        short_name=spec.short_name,
        model=model,
        paradigm=spec.paradigm,
        has_mask_head=False,
        submodule_labels=labels,
        hook_handles=handles,
        prepare_inputs_fn=prepare_inputs,
        run_fn=run_fn,
    )


# =============================================================================
# Registry
# =============================================================================

MODEL_REGISTRY: Dict[str, Callable[[torch.device], DetectionModelWrapper]] = {
    # Sanity/baseline model retained for compatibility.
    "faster_rcnn_r50": build_faster_rcnn_r50,
    "rtdetr_hf_r18": build_rtdetr_hf_r18,
    "rtdetr_hf_r50": build_rtdetr_hf_r50,
    "rtdetr_hf_r101": build_rtdetr_hf_r101,
    "grounding_dino_hf_tiny": build_grounding_dino_hf,
}


P6_MODEL_NAMES: Tuple[str, ...] = (
    "rtdetr_hf_r18",
    "rtdetr_hf_r50",
    "rtdetr_hf_r101",
    "grounding_dino_hf_tiny",
)


def get_all_model_names() -> List[str]:
    return sorted(MODEL_REGISTRY.keys())


def get_p6_model_names() -> List[str]:
    return list(P6_MODEL_NAMES)


def build_model(name: str, device: torch.device) -> DetectionModelWrapper:
    if name not in MODEL_REGISTRY:
        available = ", ".join(get_all_model_names())
        raise ValueError(f"Unknown model '{name}'. Available models: {available}")
    return MODEL_REGISTRY[name](device)
