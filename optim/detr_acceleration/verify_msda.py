"""Colab verifier for the MSDA CUDA kernel (technique #3) on Deformable-DETR.

Loads deformable_detr_r50, runs the Part 1 latency protocol, detects whether the
compiled MSDA kernel or the pure-PyTorch fallback is active, and cross-references the
Part 1 baseline (the fallback ~263 ms) to report the kernel speedup. With --ensure-ninja
it installs ninja first (must precede the Deformable import to take effect, so run it in a
FRESH runtime before any Deformable model was loaded).

Usage on Colab:
    python -m optim.detr_acceleration.verify_msda --ensure-ninja
    python -m optim.detr_acceleration.verify_msda
"""
from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path

PART1_CSV = (
    Path(__file__).resolve().parents[2] / "results" / "distill" / "baseline_detr_family.csv"
)
MODEL = "deformable_detr_r50"


def _part1_fallback_ms():
    if not PART1_CSV.exists():
        return None
    try:
        with PART1_CSV.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("model") == MODEL and r.get("latency_mean_ms"):
                    return float(r["latency_mean_ms"])
    except Exception:  # noqa: BLE001
        return None
    return None


def main(argv) -> int:
    import torch

    from optim.detr_acceleration.msda_kernel import (
        ensure_ninja, kernel_is_active, ninja_available,
    )

    if "--ensure-ninja" in argv:
        print(f"[msda] ninja before: {ninja_available()}")
        ok = ensure_ninja(quiet=True)
        print(f"[msda] ninja after ensure: {ok}  (must precede the first Deformable import)")
    else:
        print(f"[msda] ninja available: {ninja_available()}")

    if not torch.cuda.is_available():
        print("WARNING: no CUDA - the MSDA kernel needs a GPU; numbers not comparable.")

    load = importlib.import_module(f"models.detr.{MODEL}.load").load_model
    model = load()
    # Use the Part-1 protocol input (get_fixed_image, ~800x1067) - NOT the 640x640
    # op_configs.get_input - so the speedup vs the Part-1 fallback CSV is
    # apples-to-apples (same input). The matrix/other verifiers use 640x640; this
    # one matches Part-1 because the fallback number it compares against is at 800x1067.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from utils.coco_loader import get_fixed_image

        x = get_fixed_image().to(dev)
        src = "get_fixed_image (Part-1 protocol input, ~800x1067)"
    except Exception as e:  # noqa: BLE001
        print(f"[input] get_fixed_image unavailable ({e!r}); random 1x3x800x1067")
        x = torch.randn(1, 3, 800, 1067, device=dev)
        src = "random 1x3x800x1067"
    print(f"[input] {src}  shape={tuple(x.shape)}")

    from utils.loop_bench import benchmark_inference

    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)
    active = kernel_is_active()
    path = {True: "compiled CUDA kernel", False: "pure-PyTorch fallback",
            None: "unknown"}[active]

    print(f"\n[{MODEL}] MSDA path: {path}")
    print(f"  latency mean={lat['mean_ms']:.2f}ms p50={lat['p50']:.2f}ms "
          f"p95={lat['p95']:.2f}ms fps={lat['fps']:.1f}")
    fb = _part1_fallback_ms()
    if fb:
        sp = fb / lat["mean_ms"] if lat["mean_ms"] else float("nan")
        label = {True: "kernel active", False: "no kernel speedup detected",
                 None: "path unknown"}[active]
        print(f"  Part-1 fallback baseline ({fb:.1f}ms, same ~800x1067 input)  ->  "
              f"{sp:.2f}x  ({label})")
        if active is False:
            print("  NOTE: kernel not active - run with --ensure-ninja in a FRESH runtime "
                  "(before any Deformable load) to build it.")
    print("\n[framing] report the fallback (~263ms, cross-team comparable, no build) AND the "
          "kernel number (deployable). mAP is identical either way.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
