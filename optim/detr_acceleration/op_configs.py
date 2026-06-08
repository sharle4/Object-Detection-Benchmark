"""Shared (config string -> model) mapping for the DETR acceleration tooling.

Single source of truth for what each optimization config *does*: both the
whole-model matrix (run_matrix.py) and the per-op delta harness
(profile_ops.py) import build_config_model from here, so "+amp means
AutocastWrapper fp16" is defined once. Future techniques (#3 MSDA,
#4 torch.compile, #5 CUDA graphs) each add ONE branch below.

torch and the technique modules are imported lazily inside build_config_model,
so importing this module is torch-free.
"""
from __future__ import annotations

from typing import Callable

DEFAULT_MODELS = [
    "detr_r50", "conditional_detr_r50", "dab_detr_r50", "deformable_detr_r50",
]


def _loader(model_name: str) -> Callable[[], object]:
    import importlib

    return importlib.import_module(f"models.detr.{model_name}.load").load_model


def build_config_model(model_name: str, config: str, x):
    """Return (bench_model, precision, optimization, notes) for one config.

    Loads a FRESH model each time because +convbn folds weights in place.
    """
    import torch  # noqa: F401
    from optim.detr_acceleration.amp_fp16 import AutocastWrapper
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn

    load = _loader(model_name)
    m = load()

    if config == "baseline":
        return m, "fp32", "none", "in-session baseline (same fixed image)"

    if config == "+convbn":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        err = getattr(m, "_convbn_equiv_max_err", None)
        return m, "fp32", "conv+frozenbn fold", (
            f"folded {n} pairs; equiv max_err={err:.1e}; exact -> mAP=baseline"
            if err is not None else f"folded {n} pairs; exact -> mAP=baseline"
        )

    if config == "+amp":
        return AutocastWrapper(m, dtype=torch.float16), "fp16-autocast", "amp autocast", (
            "weights fp32, conv/linear/matmul activations fp16, norms/softmax fp32"
        )

    if config == "+convbn+amp":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        return AutocastWrapper(m, dtype=torch.float16), "fp16-autocast", (
            "conv+frozenbn fold + amp autocast"
        ), f"folded {n} pairs, then autocast (stacked)"

    raise ValueError(f"unknown config: {config}")
