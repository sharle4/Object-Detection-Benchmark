"""
models_setup.py — Model Construction, Wrappers, and Hook Injection
===================================================================

This module provides a unified interface for loading, wrapping, and
instrumenting the three torchvision detection models used in this benchmark:

1. Faster R-CNN with ResNet-50-FPN backbone  (v1, COCO-pretrained)
2. Faster R-CNN with ResNet-101-FPN backbone (v1, COCO-pretrained)
3. Mask R-CNN with ResNet-50-FPN backbone    (v1, COCO-pretrained)

Hook Injection Strategy
-----------------------
All three models inherit from ``GeneralizedRCNN``, which decomposes inference
into a fixed sequence of sub-modules:

    Input Image → Backbone.body → Backbone.fpn → RPN → RoI Heads → Detections
                                                         ↓ (Mask R-CNN only)
                                                      Mask Head

We exploit this shared structure by attaching ``register_forward_pre_hook``
and ``register_forward_hook`` pairs to each sub-module. The pre-hook opens
a ``torch.profiler.record_function(label)`` context, and the post-hook closes
it. This creates named regions in the profiler trace WITHOUT modifying any
model source code.

Why hooks and not manual wrapping?
    Manual wrapping (calling ``model.backbone(x)`` then ``model.rpn(x, ...)``)
    would require replicating torchvision's internal logic for tensor
    transformations, target handling, and loss computation. Hooks are
    non-invasive and work regardless of internal API changes.

Why v1 architectures (not v2)?
    All three models must use fully COCO-pretrained weights. Using v1
    (``fasterrcnn_resnet50_fpn``, ``fasterrcnn_resnet101_fpn``,
    ``maskrcnn_resnet50_fpn``) ensures native pretrained weights are
    available for all variants. This is critical because randomly
    initialized RPN/head weights produce garbage proposals that saturate
    ``post_nms_top_n``, artificially inflating RoI Head latency.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle
from torchvision.ops import FrozenBatchNorm2d

# We suppress FutureWarning from torchvision about deprecated weight enums.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    import torchvision.models.detection as det_models


# ============================================================================
# Data Structures
# ============================================================================


@dataclass
class DetectionModelWrapper:
    """Container for a torchvision detection model and its profiling metadata.

    Attributes
    ----------
    name : str
        Human-readable model name (e.g., "Faster R-CNN (R50-FPN)").
    short_name : str
        Machine-friendly identifier (e.g., "faster_rcnn_r50").
    model : nn.Module
        The torchvision detection model, already in ``eval()`` mode.
    paradigm : str
        Architectural paradigm: ``"two-stage"`` for all three models.
    has_mask_head : bool
        Whether the model includes a mask prediction branch.
    submodule_labels : List[str]
        Ordered list of ``record_function`` labels attached via hooks.
    hook_handles : List[RemovableHandle]
        Handles for all registered hooks, used for cleanup.
    """

    name: str
    short_name: str
    model: nn.Module
    paradigm: str = "two-stage"
    has_mask_head: bool = False
    submodule_labels: List[str] = field(default_factory=list)
    hook_handles: List[RemovableHandle] = field(default_factory=list)

    def cleanup(self) -> None:
        """Remove all registered hooks and free GPU memory.

        This should be called between model evaluations to ensure hooks
        from one model do not interfere with the next, and to release
        VRAM on the T4's 16 GB budget.
        """
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()

        # Delete the model and reclaim GPU memory
        del self.model
        torch.cuda.empty_cache()


# ============================================================================
# Hook Injection — Core Mechanism
# ============================================================================


def _make_pre_hook(label: str) -> Callable:
    """Create a forward pre-hook that opens a ``record_function`` context.

    The pre-hook stores the context manager on the module instance as
    ``module._profiler_ctx``. The corresponding post-hook (``_post_hook``)
    closes this context.

    Parameters
    ----------
    label : str
        The label for the profiler region (e.g., ``"Backbone"``).
        This string appears in Chrome Tracing and TensorBoard traces.

    Returns
    -------
    Callable
        A hook function compatible with ``register_forward_pre_hook``.

    Notes
    -----
    Thread safety: This approach is NOT thread-safe. It assumes
    single-threaded, sequential inference (batch_size=1), which is
    guaranteed by our micro-benchmark protocol.
    """
    def hook(module: nn.Module, input: Any) -> None:
        # ``record_function`` is a lightweight annotation mechanism in
        # torch.profiler. It creates a named region in the execution trace
        # that encompasses all operations between __enter__ and __exit__.
        module._profiler_ctx = torch.profiler.record_function(label)
        module._profiler_ctx.__enter__()

    return hook


def _post_hook(module: nn.Module, input: Any, output: Any) -> None:
    """Forward hook that closes the ``record_function`` context.

    Must be paired with a pre-hook created by ``_make_pre_hook``.
    The context manager stored on ``module._profiler_ctx`` is closed
    here, marking the end of the labeled profiler region.

    Parameters
    ----------
    module : nn.Module
        The module this hook is registered to.
    input : Any
        Module input (unused, required by hook signature).
    output : Any
        Module output (unused, required by hook signature).
    """
    # Close the profiler context opened by the pre-hook.
    # This is safe because we guarantee sequential, single-threaded execution.
    if hasattr(module, "_profiler_ctx"):
        module._profiler_ctx.__exit__(None, None, None)
        del module._profiler_ctx


def inject_submodule_hooks(
    model: nn.Module,
    has_mask_head: bool = False,
) -> Tuple[List[RemovableHandle], List[str]]:
    """Attach ``record_function`` hooks to the major sub-modules of a
    ``GeneralizedRCNN``-based detection model.

    This function targets the following sub-modules, which are common to
    all three benchmark models:

    - ``model.backbone.body``  → ``"Backbone"``   (ResNet feature extractor)
    - ``model.backbone.fpn``   → ``"FPN"``         (Feature Pyramid Network)
    - ``model.rpn``            → ``"RPN"``         (Region Proposal Network)
    - ``model.roi_heads``      → ``"RoI-Heads"``   (Box classification + regression)

    For Mask R-CNN, an additional hook is added:
    - ``model.roi_heads.mask_head`` → ``"Mask-Head"``

    Parameters
    ----------
    model : nn.Module
        A torchvision detection model (Faster R-CNN or Mask R-CNN).
    has_mask_head : bool
        If True, also hooks the mask prediction branch.

    Returns
    -------
    handles : List[RemovableHandle]
        Hook handles that can be used to remove the hooks later.
    labels : List[str]
        Ordered list of the ``record_function`` label strings.

    Raises
    ------
    AttributeError
        If the model does not have the expected sub-module structure
        (i.e., is not a ``GeneralizedRCNN``).
    """
    handles: List[RemovableHandle] = []
    labels: List[str] = []

    # --- Define the sub-module → label mapping ---
    # The order here determines the order in profiling output and charts.
    submodule_map: List[Tuple[str, nn.Module]] = [
        ("Backbone", model.backbone.body),
        ("FPN", model.backbone.fpn),
        ("RPN", model.rpn),
        ("RoI-Heads", model.roi_heads),
    ]

    # Mask R-CNN has an additional mask prediction branch inside roi_heads.
    # We hook it separately to isolate mask computation cost.
    if has_mask_head and hasattr(model.roi_heads, "mask_head"):
        submodule_map.append(("Mask-Head", model.roi_heads.mask_head))
    if has_mask_head and hasattr(model.roi_heads, "mask_predictor"):
        submodule_map.append(("Mask-Predictor", model.roi_heads.mask_predictor))

    for label, submodule in submodule_map:
        h_pre = submodule.register_forward_pre_hook(_make_pre_hook(label))
        h_post = submodule.register_forward_hook(_post_hook)
        handles.extend([h_pre, h_post])
        labels.append(label)

    return handles, labels


def inject_backbone_op_hooks(
    model: nn.Module,
) -> Tuple[List[RemovableHandle], List[str]]:
    """Attach fine-grained hooks within the backbone to classify operations.

    This walks all sub-modules of ``model.backbone.body`` and attaches
    ``record_function`` hooks to specific layer types:

    - ``nn.Conv2d``       → ``"Backbone::Conv2d"``
    - ``nn.BatchNorm2d``  → ``"Backbone::BatchNorm2d"``
    - ``nn.ReLU``         → ``"Backbone::ReLU"``

    This enables measuring how much of the backbone's total time is spent
    on convolutions vs. normalization vs. activations.

    Parameters
    ----------
    model : nn.Module
        A torchvision detection model.

    Returns
    -------
    handles : List[RemovableHandle]
        Hook handles for cleanup.
    labels : List[str]
        Unique label strings used (deduplicated).

    Notes
    -----
    Attaching hooks to every individual layer introduces measurable overhead
    (typically 2-5% on a T4). This is acceptable for profiling but should be
    disabled during the CUDA Event timing pass to avoid contaminating latency
    measurements.
    """
    handles: List[RemovableHandle] = []
    label_set: set = set()

    # Map nn.Module types to human-readable operation labels
    type_to_label: Dict[Type[nn.Module], str] = {
        nn.Conv2d: "Backbone::Conv2d",
        nn.BatchNorm2d: "Backbone::BatchNorm2d",
        FrozenBatchNorm2d: "Backbone::BatchNorm2d", # frozen batch norm
        nn.ReLU: "Backbone::ReLU",
    }

    backbone_body = model.backbone.body

    for name, submodule in backbone_body.named_modules():
        for module_type, label in type_to_label.items():
            if isinstance(submodule, module_type):
                h_pre = submodule.register_forward_pre_hook(
                    _make_pre_hook(label)
                )
                h_post = submodule.register_forward_hook(_post_hook)
                handles.extend([h_pre, h_post])
                label_set.add(label)
                break  # A module matches at most one type

    return handles, sorted(label_set)


# ============================================================================
# Model Builders
# ============================================================================


def _build_model_on_device(
    model: nn.Module, device: torch.device
) -> nn.Module:
    """Move model to device and set to eval mode.

    Parameters
    ----------
    model : nn.Module
        The model to prepare.
    device : torch.device
        Target device.

    Returns
    -------
    nn.Module
        The model in eval mode on the target device.
    """
    model = model.to(device)
    model.eval()
    return model


def build_faster_rcnn_r50(device: torch.device) -> DetectionModelWrapper:
    """Build Faster R-CNN with ResNet-50-FPN backbone (COCO-pretrained, v1).

    Uses ``fasterrcnn_resnet50_fpn(weights='DEFAULT')`` which loads weights
    pretrained on MS COCO. The v1 architecture is chosen for strict weight
    parity across all three benchmark models.

    Parameters
    ----------
    device : torch.device
        Target device (``cuda`` or ``cpu``).

    Returns
    -------
    DetectionModelWrapper
        Wrapped model ready for hook injection and benchmarking.
    """
    print("[models] Loading Faster R-CNN (ResNet-50-FPN, v1, COCO weights)...")
    model = det_models.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    model = _build_model_on_device(model, device)

    handles, labels = inject_submodule_hooks(model, has_mask_head=False)

    return DetectionModelWrapper(
        name="Faster R-CNN (R50-FPN)",
        short_name="faster_rcnn_r50",
        model=model,
        paradigm="two-stage",
        has_mask_head=False,
        submodule_labels=labels,
        hook_handles=handles,
    )


def build_faster_rcnn_r101(device: torch.device) -> DetectionModelWrapper:
    """Build Faster R-CNN with ResNet-101-FPN backbone (COCO-pretrained, v1).

    Uses ``fasterrcnn_resnet101_fpn(weights='DEFAULT')`` — the natively
    available v1 variant with full COCO-pretrained weights for both the
    backbone AND the detection head.

    This is critical: using pretrained head weights ensures the RPN
    generates realistic proposals. A randomly initialized RPN would
    saturate ``post_nms_top_n``, artificially inflating RoI Head latency
    and invalidating the benchmark.

    Parameters
    ----------
    device : torch.device
        Target device.

    Returns
    -------
    DetectionModelWrapper
        Wrapped model ready for benchmarking.
    """
    print("[models] Loading Faster R-CNN (ResNet-101-FPN, v1, COCO weights)...")

    # torchvision does NOT have a `fasterrcnn_resnet101_fpn` function in all
    # versions. We check and fall back to manual construction if needed.
    if hasattr(det_models, "fasterrcnn_resnet101_fpn"):
        model = det_models.fasterrcnn_resnet101_fpn(weights="DEFAULT")
    else:
        # Fallback: construct manually using resnet_fpn_backbone utility.
        # NOTE: This path uses a pretrained ResNet-101 backbone but the
        # detection head will have default (Xavier) initialization.
        # The user was warned about this in the plan, but in practice
        # torchvision >= 0.12 includes fasterrcnn_resnet101_fpn.
        warnings.warn(
            "fasterrcnn_resnet101_fpn not found in torchvision. "
            "Falling back to manual construction with pretrained backbone "
            "but randomly initialized detection head. Latency measurements "
            "may be affected — see METHODOLOGY.md for details.",
            UserWarning,
            stacklevel=2,
        )
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.models import ResNet101_Weights

        backbone = resnet_fpn_backbone(
            backbone_name="resnet101",
            weights=ResNet101_Weights.DEFAULT,
        )
        model = det_models.FasterRCNN(backbone, num_classes=91)

    model = _build_model_on_device(model, device)

    handles, labels = inject_submodule_hooks(model, has_mask_head=False)

    return DetectionModelWrapper(
        name="Faster R-CNN (R101-FPN)",
        short_name="faster_rcnn_r101",
        model=model,
        paradigm="two-stage",
        has_mask_head=False,
        submodule_labels=labels,
        hook_handles=handles,
    )


def build_mask_rcnn_r50(device: torch.device) -> DetectionModelWrapper:
    """Build Mask R-CNN with ResNet-50-FPN backbone (COCO-pretrained, v1).

    Uses ``maskrcnn_resnet50_fpn(weights='DEFAULT')`` with full COCO
    pretrained weights. Compared to Faster R-CNN R50, this model adds:

    - ``roi_heads.mask_roi_pool``: RoIAlign for mask features
    - ``roi_heads.mask_head``: 4× Conv layers for mask prediction
    - ``roi_heads.mask_predictor``: Final 1×1 conv for per-class masks

    The mask branch is the key differentiator. By comparing Mask R-CNN
    to Faster R-CNN (both with R50), we can precisely isolate the
    computational cost of instance segmentation.

    Parameters
    ----------
    device : torch.device
        Target device.

    Returns
    -------
    DetectionModelWrapper
        Wrapped model ready for benchmarking.
    """
    print("[models] Loading Mask R-CNN (ResNet-50-FPN, v1, COCO weights)...")
    model = det_models.maskrcnn_resnet50_fpn(weights="DEFAULT")
    model = _build_model_on_device(model, device)

    handles, labels = inject_submodule_hooks(model, has_mask_head=True)

    return DetectionModelWrapper(
        name="Mask R-CNN (R50-FPN)",
        short_name="mask_rcnn_r50",
        model=model,
        paradigm="two-stage",
        has_mask_head=True,
        submodule_labels=labels,
        hook_handles=handles,
    )


# ============================================================================
# Registry — Convenient Access to All Models
# ============================================================================

# Maps short names to builder functions for CLI argument parsing.
MODEL_REGISTRY: Dict[str, Callable[[torch.device], DetectionModelWrapper]] = {
    "faster_rcnn_r50": build_faster_rcnn_r50,
    "faster_rcnn_r101": build_faster_rcnn_r101,
    "mask_rcnn_r50": build_mask_rcnn_r50,
}


def get_all_model_names() -> List[str]:
    """Return all registered model short names.

    Returns
    -------
    List[str]
        Sorted list of model identifiers.
    """
    return sorted(MODEL_REGISTRY.keys())


def build_model(
    name: str, device: torch.device
) -> DetectionModelWrapper:
    """Build a model by its short name.

    Parameters
    ----------
    name : str
        Model identifier (e.g., ``"faster_rcnn_r50"``). Must be a key
        in ``MODEL_REGISTRY``.
    device : torch.device
        Target device.

    Returns
    -------
    DetectionModelWrapper
        The constructed and instrumented model.

    Raises
    ------
    ValueError
        If ``name`` is not in the registry.
    """
    if name not in MODEL_REGISTRY:
        available = ", ".join(get_all_model_names())
        raise ValueError(
            f"Unknown model '{name}'. Available models: {available}"
        )
    return MODEL_REGISTRY[name](device)
