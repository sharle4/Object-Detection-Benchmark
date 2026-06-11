"""The stacked per-op-winner config — DETR accel technique #8 (+superfast).

The first T4 profile_ops run showed there is no single best config — the right
precision/backend is op-type-dependent. +superfast combines each op-type's
measured winner instead of one blunt config:

  1. conv+FrozenBN fold (#1) — removes ~13.5 ms of FrozenBN everywhere,
  2. backbone-scoped FP16 autocast (#5; + encoder on Deformable) — keeps AMP's
     Conv2d / encoder-GEMM wins, avoids the bs=1 head-Linear regression,
  3. torch.compile (mode="default", FP32) on the transformer head — the part
     where compile wins (#4 finding); the head stays FP32 because compile does
     NOT rescue AMP's cast overhead there. mode is "default", NOT
     "reduce-overhead": the first T4 matrix run showed that two SEPARATELY
     compiled reduce-overhead submodules (encoder + decoder, each with HF
     graph breaks) clash in their CUDA-graph step bookkeeping and crash with
     "accessing tensor output of CUDAGraphs that has been overwritten by a
     subsequent run". mode="default" keeps the fusion wins without cudagraphs;
     the full-cudagraph path is covered by whole-model +compile+amp /
     +compile+amp-backbone,
  4. cudnn.benchmark scope (#6) — re-autotunes the folded convs (wall-clock
     measured ~no-op, kept for now: harmless and cheap).

Per-model plan (pure helper superfast_plan, locally tested):
  detr/cond/dab: amp=[model.backbone], compile=[model.encoder, model.decoder]
  deformable:    amp=[model.backbone, model.encoder], compile=[model.decoder]
  (Deformable's encoder is AMP's 3.07x GEMM win, so it is autocast, not
  compiled; +compile+amp already covers the compiled-amp variant there.)

In profile_ops, the compiled head's leaf regions collapse into `fused/other`
(the known +compile attribution artifact); the backbone rows stay attributable.
Lossy: validate via mAP (accept <= 0.3 drop, flag larger).

torch-free at import (superfast_plan is locally unit-tested); the apply path
imports the lever modules lazily and is Colab-verified.
"""
from __future__ import annotations

from typing import Dict, List

from optim.detr_acceleration.selective_amp import (
    BACKBONE_PATH,
    ENCODER_PATH,
    apply_selective_autocast,
    resolve_module,
)

DECODER_PATH = "model.decoder"


def superfast_plan(model_class_name: str) -> Dict[str, List[str]]:
    """Which submodules get AMP and which get compiled, per model class."""
    if "Deformable" in model_class_name:
        return {"amp": [BACKBONE_PATH, ENCODER_PATH], "compile": [DECODER_PATH]}
    return {"amp": [BACKBONE_PATH], "compile": [ENCODER_PATH, DECODER_PATH]}


def apply_superfast(model, *, sample_input):
    """Compose fold + scoped amp + head compile + cudnn-benchmark scope.

    Mutates `model` in place (safe: build_config_model loads a fresh model per
    config) and returns (wrapped_model, notes). The convbn sub-step keeps its
    scale-aware equivalence gate; the stack as a whole is lossy (mAP validates).
    """
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn
    from optim.detr_acceleration.cudnn_benchmark import wrap_cudnn_benchmark
    from optim.detr_acceleration.torch_compile import compile_model

    plan = superfast_plan(type(model).__name__)

    fuse_conv_frozen_bn(model, sample_input=sample_input, atol=1e-4, rtol=1e-3)
    n = getattr(model, "_convbn_folded_pairs", "?")

    apply_selective_autocast(model, plan["amp"])

    for path in plan["compile"]:
        parent_path, _, child = path.rpartition(".")
        parent = resolve_module(model, parent_path) if parent_path else model
        # mode="default": separately-compiled reduce-overhead submodules hit a
        # CUDAGraphs buffer-overwrite RuntimeError on T4 (see module docstring).
        setattr(parent, child, compile_model(getattr(parent, child), mode="default"))

    notes = (
        f"convbn folded {n} pairs + amp on {'+'.join(plan['amp'])} + "
        f"compile(default, fp32) on {'+'.join(plan['compile'])} + "
        "cudnn.benchmark scope"
    )
    return wrap_cudnn_benchmark(model), notes
