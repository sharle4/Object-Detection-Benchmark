"""Colab verifier for the cudnn.benchmark scope (technique #6).

Benches baseline / +convbn / +cudnnbench / +convbn+cudnnbench with the Part 1
protocol on the report-protocol 640x640 input, then answers the recovery
hypothesis directly: does benchmark-mode re-autotuning recover the ~3-6 ms
Conv2d regression that the fold introduced (convbn net ~7 ms -> toward
~13 ms)? With --map, validates +convbn+cudnnbench (accept <= 0.3 drop).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_cudnn_bench detr_r50
    python -m optim.detr_acceleration.verify_cudnn_bench detr_r50 --map
"""
from __future__ import annotations

import sys

CONFIGS = ["baseline", "+convbn", "+cudnnbench", "+convbn+cudnnbench"]


def verify(model_name: str, run_map: bool = False) -> None:
    from optim.detr_acceleration.op_configs import get_input
    from optim.detr_acceleration.verify_common import (
        bench_configs,
        print_table,
        report_map,
    )

    print(f"\n========== {model_name}  (cudnn.benchmark, technique #6) ==========")
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    results = bench_configs(model_name, CONFIGS, x)
    print_table(results)

    lat = {c: l for c, l, _ in results if l is not None}
    if "+convbn" in lat and "+convbn+cudnnbench" in lat:
        rec = lat["+convbn"]["p50"] - lat["+convbn+cudnnbench"]["p50"]
        print(f"  [verdict] benchmark-mode recovered {rec:+.2f} ms of the "
              f"post-fold conv regression (+convbn {lat['+convbn']['p50']:.2f} "
              f"-> +convbn+cudnnbench {lat['+convbn+cudnnbench']['p50']:.2f} ms p50)")
    if "baseline" in lat and "+cudnnbench" in lat:
        solo = lat["baseline"]["p50"] - lat["+cudnnbench"]["p50"]
        print(f"  [verdict] benchmark-mode alone (no fold): {solo:+.2f} ms vs baseline")

    if run_map:
        report_map(model_name, x, ["+convbn+cudnnbench"])


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - cudnn benchmark needs a GPU.")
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
