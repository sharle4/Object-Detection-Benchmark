"""Backbone-scoped FP16 autocast — DETR accel technique #5 (+amp-backbone).

Per-op T4 finding (the lever's justification): full-model autocast (+amp,
technique #2) wins on the backbone Conv2d (detr 1.6x, deformable 2.05x) and on
Deformable's encoder Linear (3.07x — the ~13k multi-scale-token GEMMs), but
REGRESSES the transformer-head Linear 0.50–0.67x (−4 to −12 ms) on
detr/cond/dab: at bs=1 the decoder matmuls are tiny and the FP16 cast overhead
beats the Tensor-Core benefit. This lever scopes autocast to where it wins —
the backbone (plus, on Deformable, the encoder) — and keeps the head FP32.

Mechanism: patch each scoped submodule's `forward` in place with a closure that
runs the original forward under torch.autocast(cuda, fp16) and casts every
floating tensor in the output back to FP32 (the boundary cast — without it the
FP16 features meet an FP32 head Linear and we get the documented
`mat1 and mat2 must have the same dtype` failure). In-place patching is safe
because build_config_model loads a FRESH model per config.

Lossy (like #2): no equivalence assert; validate via mAP (accept <= 0.3 drop).

torch is imported lazily so scoped_module_paths / resolve_module stay
torch-free and locally unit-testable (the local env has no torch).
"""
from __future__ import annotations

from typing import List, Optional

BACKBONE_PATH = "model.backbone"
ENCODER_PATH = "model.encoder"


def scoped_module_paths(model_class_name: str) -> List[str]:
    """Dotted paths to autocast for one model class.

    All four HF variants (Detr/ConditionalDetr/DabDetr/DeformableDetr
    ForObjectDetection) expose the ResNet backbone at `model.backbone`.
    Deformable additionally gets its encoder: the per-op data showed its
    encoder GEMMs are AMP's single biggest win (3.07x), while the small
    models' encoders sit with the head on the regression side.
    """
    if "Deformable" in model_class_name:
        return [BACKBONE_PATH, ENCODER_PATH]
    return [BACKBONE_PATH]


def resolve_module(root, path: str):
    """getattr-chain `root.a.b` for path "a.b", with a helpful error.

    On a missing attribute, lists the available named_children (when the node
    is an nn.Module) so the harness `notes` column says what WAS there.
    """
    obj = root
    for part in path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            avail = None
            nc = getattr(obj, "named_children", None)
            if callable(nc):
                try:
                    avail = [n for n, _ in nc()]
                except Exception:  # noqa: BLE001
                    avail = None
            raise AttributeError(
                f"cannot resolve '{path}': no attribute '{part}' on "
                f"{type(obj).__name__}"
                + (f" (children: {avail})" if avail is not None else "")
            ) from None
    return obj


def _cast_floats(obj, dtype):
    """Recursively cast floating tensors to `dtype`, preserving structure.

    Handles tensors, tuples (incl. namedtuples), lists and dict-likes (incl.
    HF ModelOutput — mutated in place, which keeps its type and attribute
    sync). Non-floating tensors (bool masks, int indices) and non-tensor
    leaves pass through unchanged.
    """
    import torch

    if torch.is_tensor(obj):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        vals = [_cast_floats(o, dtype) for o in obj]
        return type(obj)(*vals) if hasattr(obj, "_fields") else tuple(vals)
    if isinstance(obj, list):
        return [_cast_floats(o, dtype) for o in obj]
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = _cast_floats(obj[k], dtype)
        return obj
    return obj


def apply_selective_autocast(model, paths: Optional[List[str]] = None, *,
                             dtype=None):
    """Patch each scoped submodule to run under fp16 autocast, outputs fp32.

    Mutates `model` in place and returns it. `paths` defaults to
    scoped_module_paths(type(model).__name__). Without CUDA the original
    forward runs unchanged (keeps CPU unit tests runnable; cuda autocast is
    meaningless there anyway).
    """
    import functools

    import torch

    if dtype is None:
        dtype = torch.float16
    if paths is None:
        paths = scoped_module_paths(type(model).__name__)

    for path in paths:
        module = resolve_module(model, path)
        orig = module.forward

        @functools.wraps(orig)
        def wrapped(*args, _orig=orig, _dtype=dtype, **kwargs):
            if not torch.cuda.is_available():
                return _orig(*args, **kwargs)
            with torch.autocast(device_type="cuda", dtype=_dtype):
                out = _orig(*args, **kwargs)
            return _cast_floats(out, torch.float32)

        module.forward = wrapped
        module._selective_autocast = True  # type: ignore[attr-defined]

    model._selective_amp_paths = list(paths)  # type: ignore[attr-defined]
    return model
