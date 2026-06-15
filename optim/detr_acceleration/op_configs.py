"""Shared (config string -> model) mapping for the DETR acceleration tooling.

Single source of truth for what each optimization config *does*: both the
whole-model matrix (run_matrix.py) and the per-op delta harness
(profile_ops.py) import build_config_model from here, so "+amp means
AutocastWrapper fp16" is defined once. Per-config techniques add ONE branch
below (#1 convbn, #2 amp, #4 torch.compile, #5 amp-backbone have). #3 MSDA
is deliberately NOT here - it's a global build-time kernel gate, not a
per-instance transform, so it lives in verify_msda.py (see msda_kernel.py).

It also owns get_input (the fixed 640x640 benchmark image), so the whole-model
matrix and the per-op harness provably measure the IDENTICAL input - if the
resize protocol ever changes, it changes in one place for both tools.

torch and the technique modules are imported lazily inside the functions, so
importing this module is torch-free.
"""
from __future__ import annotations

from typing import Callable

DEFAULT_MODELS = [
    "detr_r50", "conditional_detr_r50", "dab_detr_r50", "deformable_detr_r50",
]

# Every config string build_config_model understands, in canonical matrix
# order. Torch-free so the local drift-guard test (test_op_configs.py) can
# assert run_matrix.BASE_CONFIGS / profile_ops.PROFILED_CONFIGS stay in sync.
KNOWN_CONFIGS = [
    "baseline", "+convbn", "+amp", "+convbn+amp",
    "+amp-backbone", "+convbn+amp-backbone",
    "+cudnnbench", "+convbn+cudnnbench",
    "+chlast+amp-backbone", "+convbn+chlast+amp-backbone",
    "+compile", "+compile+amp", "+compile+amp-backbone",
    "+superfast",
    "+trt", "+trt-int8",
]


def _loader(model_name: str) -> Callable[[], object]:
    import importlib

    return importlib.import_module(f"models.detr.{model_name}.load").load_model


def get_input(size: int = 640):
    """Fixed 640x640 input — the Part 1 / report protocol (Section 2, Table 8).

    get_fixed_image is the team's COCO image but DETR-preprocessed to 800x1067
    (shortest side 800), which runs ~8% slower than the report's 640x640 square.
    Latency is content-independent, so we resize that image to size x size to
    reproduce the baseline the report cites (DETR R50 ~77.8 ms) and keep the
    matrix consistent with Section 7. Shared by run_matrix and profile_ops so
    both tools measure the identical input.
    """
    import torch
    import torch.nn.functional as F

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from utils.coco_loader import get_fixed_image

        x = get_fixed_image().to(dev)
        if tuple(x.shape[-2:]) != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return x, f"get_fixed_image resized to {size}x{size} (report protocol)"
    except Exception as e:  # noqa: BLE001
        print(f"[input] get_fixed_image unavailable ({e!r}); random {size}x{size}")
        return torch.randn(1, 3, size, size, device=dev), f"random {size}x{size}"


def build_config_model(model_name: str, config: str, x):
    """Return (bench_model, precision, optimization, notes) for one config.

    Loads a FRESH model each time because +convbn folds weights in place.
    """
    import torch  # noqa: F401
    from optim.detr_acceleration.amp_fp16 import AutocastWrapper
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn
    from optim.detr_acceleration.selective_amp import (
        apply_selective_autocast,
        scoped_module_paths,
    )
    from optim.detr_acceleration.cudnn_benchmark import wrap_cudnn_benchmark
    from optim.detr_acceleration.channels_last import (
        apply_channels_last,
        wrap_channels_last_input,
    )
    from optim.detr_acceleration.torch_compile import compile_model
    from optim.detr_acceleration.superfast import apply_superfast

    # Reset dynamo/inductor state so a failed compiled config can't poison the
    # rest of the matrix: the first T4 matrix run showed one +superfast
    # CUDA-graph RuntimeError turning EVERY later +compile cell (all models)
    # into a bare AssertionError in the same process. Best-effort.
    try:
        torch._dynamo.reset()
    except Exception:  # noqa: BLE001
        pass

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

    if config == "+amp-backbone":
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        return m, "fp16-autocast(scoped)", "backbone-scoped amp", (
            f"autocast only {'+'.join(paths)}; head fp32 (keeps the "
            "Conv2d/encoder-GEMM win, drops the bs=1 head-Linear regression)"
        )

    if config == "+convbn+amp-backbone":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        return m, "fp16-autocast(scoped)", (
            "conv+frozenbn fold + backbone-scoped amp"
        ), f"folded {n} pairs, then autocast only {'+'.join(paths)} (superfast minus head-compile)"

    if config == "+cudnnbench":
        return wrap_cudnn_benchmark(m), "fp32", "cudnn.benchmark scope", (
            "cudnn autotune, fixed shapes; flag scoped to forward, restored after"
        )

    if config == "+convbn+cudnnbench":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        return wrap_cudnn_benchmark(m), "fp32", (
            "conv+frozenbn fold + cudnn.benchmark"
        ), f"folded {n} pairs; benchmark-mode re-autotunes the folded convs"

    if config == "+chlast+amp-backbone":
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        apply_channels_last(m)
        return wrap_channels_last_input(m), "fp16-autocast(scoped)", (
            "channels_last + backbone-scoped amp"
        ), (
            f"NHWC weights+input; autocast only {'+'.join(paths)} "
            "(delta vs +amp-backbone isolates the layout effect)"
        )

    if config == "+convbn+chlast+amp-backbone":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        apply_channels_last(m)
        return wrap_channels_last_input(m), "fp16-autocast(scoped)", (
            "conv+frozenbn fold + channels_last + backbone-scoped amp"
        ), (
            f"folded {n} pairs; NHWC weights+input; autocast only {'+'.join(paths)} "
            "(best-eager candidate from the first matrix run)"
        )

    if config == "+compile":
        return compile_model(m), "fp32", "torch.compile reduce-overhead", (
            "torch.compile(mode=reduce-overhead, fullgraph=False, dynamic=False); "
            "first call compiles, absorbed by warmup"
        )

    if config == "+compile+amp":
        return AutocastWrapper(compile_model(m), dtype=torch.float16), "fp16-autocast", (
            "torch.compile reduce-overhead + amp autocast"
        ), "compiled graph run under fp16 autocast (stacked)"

    if config == "+compile+amp-backbone":
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        return compile_model(m), "fp16-autocast(scoped)", (
            "torch.compile reduce-overhead + backbone-scoped amp"
        ), (
            f"whole-model compile over the scoped-amp model (autocast {'+'.join(paths)}, "
            "head fp32); targets cond/dab where blunt +compile+amp drags the fp16 head"
        )

    if config == "+superfast":
        bm, notes = apply_superfast(m, sample_input=x)
        return bm, "fp16-autocast(scoped)", (
            "superfast stack (convbn + amp-backbone + compile-head + cudnnbench)"
        ), notes

    if config in ("+trt", "+trt-int8"):
        from optim.detr_acceleration.tensorrt_compile import (
            compile_tensorrt,
            make_calibration_loader,
        )

        if config == "+trt":
            bm = compile_tensorrt(m, sample_input=x, precision="fp16")
            return bm, "fp16", "tensorrt fp16", (
                "torch_tensorrt dynamo, static 640x640 engine, fp16 tensor cores "
                "(deployable number; mAP validate at 640)"
            )
        calib = make_calibration_loader(n=128)
        bm = compile_tensorrt(m, sample_input=x, precision="int8", calib_loader=calib)
        return bm, "int8/fp16(mixed)", "tensorrt int8-backbone+fp16-head", (
            "modelopt PTQ: backbone INT8, head FP16; calib=128 COCO imgs; "
            "deployable mAP@640 (not comparable to native-800 mAP)"
        )

    raise ValueError(f"unknown config: {config}")
