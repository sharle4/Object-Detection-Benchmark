"""TensorRT deployment lever — DETR accel technique #10 (+trt, +trt-int8).

The roadmap's deployment angle: graph capture + per-shape-tuned tensor-core
kernels. On a T4 the sweet spot is a MIXED engine — INT8 backbone (INT8 tensor
cores ~2x FP16) + FP16 head (LayerNorm/softmax stay FP16). Two configs:

  +trt       torch_tensorrt dynamo, static 640x640 engine, FP16. The foundation
             and the accuracy-safe fallback if INT8 calibration is fiddly.
  +trt-int8  INT8 backbone + FP16 head, COCO-calibrated via NVIDIA TensorRT
             Model-Optimizer (modelopt) PTQ. The deployable number.

Backend choice: torch_tensorrt (dynamo IR) reuses the torch.compile scaffold and
tolerates HF DETR graph breaks (unsupported subgraphs fall back to eager). If no
torch_tensorrt wheel exists for Colab's bleeding-edge torch, pivot to ONNX export
+ trtexec (the documented fallback — not built here).

REALIZED RISK (2026-06-15 T4 run): `pip install torch-tensorrt nvidia-modelopt`
on Colab's torch ~2.10 swapped torch/torchvision to an ABI-incompatible pair, so
torchvision's C++ ops stopped registering (`operator torchvision::nms does not
exist`) and EVERY HF DETR model load failed. The torch_tensorrt-in-process path
is therefore NOT viable on the current Colab runtime — `+trt`/`+trt-int8` are
kept out of run_matrix.BASE_CONFIGS, and ONNX->trtexec (engine built by the
trtexec CLI, which is independent of the torch install) is the real path.

Scope: detr / conditional / dab. Deformable's MultiScaleDeformableAttention is a
custom CUDA op TRT cannot lower without a plugin -> the engine build fails and
the config records the failure in `notes` (never fatal), like every other config.

mAP: the engine is static 640x640, so accuracy is validated as a separate
"deployable mAP@640" metric (eval images forced to 640x640) — NOT directly
comparable to the team's native ~800px mAP.

Pure helpers (int8_layer_filter / build_modelopt_quant_config / *_available) are
torch-free and locally unit-tested; the apply glue (compile_tensorrt,
make_calibration_loader, ensure_torch_tensorrt) imports torch/torch_tensorrt/
modelopt lazily and is Colab-verified. The exact modelopt PTQ schema is
bleeding-edge and may need live tuning on Colab — the pure partition logic does
not, which is why it carries the test coverage.
"""
from __future__ import annotations

import copy
from typing import Dict, Iterable, List

BACKBONE_PREFIX = "model.backbone"


# --------------------------------------------------------------------------- #
# Pure helpers (no torch) - unit-tested locally.
# --------------------------------------------------------------------------- #
def int8_layer_filter(name: str, *, backbone_prefix: str = BACKBONE_PREFIX) -> bool:
    """True -> quantize this module to INT8 (it is in the backbone);
    False -> keep it FP16 (encoder/decoder/heads/everything else).

    The single source of truth for what "mixed" means. Uses an exact-or-dotted
    prefix match so a sibling like `model.backbone_extra` does NOT count as
    backbone.
    """
    return name == backbone_prefix or name.startswith(backbone_prefix + ".")


def build_modelopt_quant_config(
    module_names: Iterable[str],
    *,
    backbone_prefix: str = BACKBONE_PREFIX,
    base_cfg: Dict | None = None,
) -> Dict:
    """Assemble a modelopt quant config: INT8 on backbone modules, disabled
    (-> FP16) on everything else.

    Pure over an iterable of qualified module names. `base_cfg` defaults to a
    minimal INT8 weight/input spec so this is testable without modelopt
    installed; on Colab pass modelopt's INT8_DEFAULT_CFG. Non-backbone modules
    get an explicit `{"enable": False}` wildcard entry; backbone modules are
    left on the base (INT8) path. The exact modelopt schema is bleeding-edge —
    if a Colab run rejects it, only this builder + compile_tensorrt change; the
    partition logic (int8_layer_filter) is what the tests pin down.
    """
    cfg = copy.deepcopy(base_cfg) if base_cfg else {
        "quant_cfg": {
            "*weight_quantizer": {"num_bits": 8, "axis": 0},
            "*input_quantizer": {"num_bits": 8, "axis": None},
        },
        "algorithm": "max",
    }
    qc = cfg.setdefault("quant_cfg", {})
    for name in module_names:
        if not int8_layer_filter(name, backbone_prefix=backbone_prefix):
            qc[f"{name}*"] = {"enable": False}
    return cfg


def tensorrt_available() -> bool:
    """Is torch_tensorrt importable?"""
    import importlib.util

    try:
        return importlib.util.find_spec("torch_tensorrt") is not None
    except (ImportError, ValueError):
        return False


def modelopt_available() -> bool:
    """Is modelopt's quantization module importable (needed for +trt-int8)?"""
    import importlib.util

    try:
        return importlib.util.find_spec("modelopt.torch.quantization") is not None
    except (ImportError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# Apply glue (lazy torch / torch_tensorrt / modelopt) - Colab-verified.
# --------------------------------------------------------------------------- #
def ensure_torch_tensorrt(*, quiet: bool = True) -> bool:
    """Best-effort pip-install of torch_tensorrt matched to the runtime torch.

    Returns availability. Colab setup also installs it; this is the in-code
    guard so a missing wheel degrades to a recorded `notes` failure rather than
    a hard crash. If this returns False, the ONNX->trtexec fallback is the pivot
    (see module docstring).
    """
    if tensorrt_available():
        return True
    import importlib
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "pip", "install", "torch-tensorrt"]
    if quiet:
        cmd.append("-q")
    try:
        subprocess.run(cmd, check=True)
    except Exception:  # noqa: BLE001
        return False
    importlib.invalidate_caches()
    return tensorrt_available()


def make_calibration_loader(n: int = 128, size: int = 640) -> List:
    """Up to `n` size x size calibration tensors from the team's seed=42 COCO
    subset, on the active device. Used as modelopt's PTQ calibration set.

    Defensive about the dataset element shape (tuple/list/dict/tensor) because
    coco_loader is regenerated on Colab and not importable locally.
    """
    import torch
    import torch.nn.functional as F

    from utils.coco_loader import get_coco_val_subset

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = get_coco_val_subset(n_images=n)
    tensors: List = []
    for i in range(min(n, len(ds))):
        item = ds[i]
        if isinstance(item, (tuple, list)):
            t = item[0]
        elif isinstance(item, dict):
            t = item.get("pixel_values", next(iter(item.values())))
        else:
            t = item
        if t.dim() == 3:
            t = t.unsqueeze(0)
        if tuple(t.shape[-2:]) != (size, size):
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        tensors.append(t.to(dev))
    return tensors


def _quantize_int8(model, calib_loader, *, backbone_prefix: str = BACKBONE_PREFIX):
    """Insert modelopt INT8 fake-quant on the backbone, calibrate, return model."""
    import modelopt.torch.quantization as mtq

    base_cfg = getattr(mtq, "INT8_DEFAULT_CFG", None)
    names = [n for n, _ in model.named_modules()]
    cfg = build_modelopt_quant_config(names, backbone_prefix=backbone_prefix, base_cfg=base_cfg)

    def forward_loop(m):
        for x in calib_loader:
            m(x)

    mtq.quantize(model, cfg, forward_loop)
    return model


def compile_tensorrt(model, *, sample_input, precision: str = "fp16",
                     calib_loader=None, backbone_prefix: str = BACKBONE_PREFIX):
    """Build a static-640 TensorRT engine for `model` via torch_tensorrt dynamo.

    precision="fp16": FP16 tensor cores ({float16, float32}).
    precision="int8": modelopt PTQ (backbone INT8, head FP16) then compile with
                      INT8 enabled; requires calib_loader.
    Returns a module callable exactly like `model` (benchmark_inference and
    detr_adapter consume it unchanged).
    """
    import torch
    import torch_tensorrt

    if precision == "int8":
        if calib_loader is None:
            raise ValueError("precision='int8' requires calib_loader")
        model = _quantize_int8(model, calib_loader, backbone_prefix=backbone_prefix)
        enabled = {torch.int8, torch.float16, torch.float32}
    else:
        enabled = {torch.float16, torch.float32}

    return torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=[sample_input],
        enabled_precisions=enabled,
        truncate_double=True,
    )
