"""Colab verifier for the superfast stack (technique #8, +superfast).

Benches baseline, each contributing single lever (+convbn, +amp-backbone,
+convbn+cudnnbench, +compile) and +superfast with the Part 1 protocol on the
report-protocol 640x640 input, then answers the acceptance question directly:
does the stack beat the best single lever?

--map evaluates +superfast mAP (accept <= 0.3 drop). NOTE: the compiled head
is dynamic=False, so the variable-size mAP images trigger recompiles until
dynamo's cache limit, after which it falls back to eager — the mAP number is
still valid, but the pass is slow and mostly exercises eager numerics; the
compile-only numerics are covered by verify_compile --map.

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_superfast detr_r50
    python -m optim.detr_acceleration.verify_superfast detr_r50 --map
"""
from __future__ import annotations

import sys

CONFIGS = [
    "baseline", "+convbn", "+amp-backbone", "+convbn+cudnnbench",
    "+compile", "+superfast",
]


def verify(model_name: str, run_map: bool = False) -> None:
    from optim.detr_acceleration.op_configs import get_input
    from optim.detr_acceleration.verify_common import (
        bench_configs,
        print_table,
        report_map,
    )

    print(f"\n========== {model_name}  (+superfast, technique #8) ==========")
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    results = bench_configs(model_name, CONFIGS, x)
    print_table(results)

    lat = {c: l for c, l, _ in results if l is not None}
    singles = {c: l for c, l in lat.items() if c not in ("baseline", "+superfast")}
    if singles and "+superfast" in lat:
        best_cfg = min(singles, key=lambda c: singles[c]["p50"])
        best, sf = singles[best_cfg]["p50"], lat["+superfast"]["p50"]
        if sf < best:
            print(f"  [verdict] +superfast ({sf:.2f} ms p50) BEATS the best "
                  f"single lever {best_cfg} ({best:.2f} ms) by {best - sf:.2f} ms")
        else:
            print(f"  [verdict] +superfast ({sf:.2f} ms p50) does NOT beat "
                  f"{best_cfg} ({best:.2f} ms) — investigate before reporting")
    elif "+superfast" not in lat:
        print("  [verdict] +superfast FAILED to build/run - see notes above")

    if run_map:
        report_map(model_name, x, ["+superfast"])


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - the stack needs a GPU.")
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
