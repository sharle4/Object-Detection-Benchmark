"""Colab verifier for backbone-scoped AMP (technique #5, +amp-backbone).

Benches baseline vs full-model +amp vs +amp-backbone with the Part 1 protocol
on the report-protocol 640x640 input (op_configs.get_input). The per-op T4
finding this lever answers: full +amp regresses the head Linear 0.50-0.67x at
bs=1 while the backbone Conv2d (and Deformable's encoder GEMMs) win — scoping
autocast to the backbone keeps the win and drops the regression (clearest on
conditional/dab, where full +amp was nearly a wash in the head).

Also prints the FP16/FP32 leaf split per region (the head staying all-FP32 is
the structural check) and, with --map, mAP for +amp and +amp-backbone
(accept <= 0.3 drop, flag larger).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_amp_backbone detr_r50
    python -m optim.detr_acceleration.verify_amp_backbone conditional_detr_r50 dab_detr_r50 --map
"""
from __future__ import annotations

import sys

CONFIGS = ["baseline", "+amp", "+amp-backbone"]


def _dtype_split_by_region(model_name: str, x):
    """{region: {dtype: n_leaves}} for the +amp-backbone-built model.

    capture_activation_dtypes with autocast=False: the patched submodules
    enter autocast themselves, so fp16 leaf outputs appear exactly where the
    scope is. Everything outside the scoped paths buckets to "head/other".
    """
    from collections import Counter

    from optim.detr_acceleration.amp_fp16 import capture_activation_dtypes
    from optim.detr_acceleration.op_configs import build_config_model
    from optim.detr_acceleration.selective_amp import scoped_module_paths

    m = build_config_model(model_name, "+amp-backbone", x)[0]
    paths = scoped_module_paths(type(m).__name__)
    dtypes = capture_activation_dtypes(m, x, autocast=False)
    split: dict = {}
    for key, dt in dtypes.items():
        qual = key.rsplit("::", 1)[0]
        region = next(
            (p for p in paths if qual == p or qual.startswith(p + ".")),
            "head/other",
        )
        split.setdefault(region, Counter())[dt] += 1
    return {k: dict(v) for k, v in split.items()}


def verify(model_name: str, run_map: bool = False) -> None:
    from optim.detr_acceleration.op_configs import get_input
    from optim.detr_acceleration.verify_common import (
        bench_configs,
        print_table,
        report_map,
    )

    print(f"\n========== {model_name}  (+amp-backbone, technique #5) ==========")
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    results = bench_configs(model_name, CONFIGS, x)
    print_table(results)

    try:
        split = _dtype_split_by_region(model_name, x)
        for region, counts in split.items():
            print(f"  [dtypes] {region}: {counts}")
        head = split.get("head/other", {})
        fp16_in_head = sum(v for k, v in head.items() if "float16" in k)
        if fp16_in_head == 0:
            print("  [check] head stayed FP32")
        else:
            print(f"  [check] WARNING: {fp16_in_head} fp16 leaves in the head")
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()

    if run_map:
        report_map(model_name, x, ["+amp", "+amp-backbone"])


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - fp16 autocast needs a GPU.")
    run_map = "--map" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_map=run_map)
        except Exception:  # noqa: BLE001
            import traceback

            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
