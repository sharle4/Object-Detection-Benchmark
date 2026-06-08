"""Colab verifier for torch.compile on a real DETR-family model.

Benchmarks three configs with the Part 1 protocol (50 warmup + 1000 iters,
torch.cuda.Event): baseline FP32, +compile (reduce-overhead), +compile+amp.
The 50-iter warmup absorbs the one-time compilation. With --map, reports each
config's mAP vs the FP32 baseline (flagging a drop > 0.3).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_compile detr_r50
    python -m optim.detr_acceleration.verify_compile detr_r50 --map
"""
from __future__ import annotations

import importlib
import sys

import torch

from optim.detr_acceleration.amp_fp16 import AutocastWrapper
from optim.detr_acceleration.torch_compile import compile_model

MAP_DROP_TOL = 0.3  # accept up to this absolute mAP drop vs FP32 baseline


def _load_model(model_name: str) -> torch.nn.Module:
    return importlib.import_module(f"models.detr.{model_name}.load").load_model()


def _get_input():
    from optim.detr_acceleration.op_configs import get_input

    return get_input()


def _bench(model, x):
    from utils.loop_bench import benchmark_inference

    return benchmark_inference(model, x, n_warmup=50, n_iters=1000)


def _maybe_map(model):
    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(model, ds, output_adapter=detr_adapter)["mAP"]


def verify(model_name: str, run_map: bool = False) -> dict:
    print(f"\n========== {model_name}  (torch.compile) ==========")
    x, src = _get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}  device={x.device}")
    out = {"model": model_name, "input_source": src, "configs": {}}

    # --- baseline FP32 ---
    m = _load_model(model_name)
    lat_base = _bench(m, x)
    out["configs"]["baseline_fp32"] = {"lat": lat_base}
    print(f"[baseline fp32] mean={lat_base['mean_ms']:.2f}ms p95={lat_base['p95']:.2f}ms "
          f"fps={lat_base['fps']:.1f}")

    # --- +compile (reduce-overhead) ---
    try:
        cm = compile_model(_load_model(model_name))
        lat_c = _bench(cm, x)
        out["configs"]["compile"] = {"lat": lat_c}
        sp = lat_base["mean_ms"] / lat_c["mean_ms"]
        print(f"[+compile     ] mean={lat_c['mean_ms']:.2f}ms p95={lat_c['p95']:.2f}ms "
              f"fps={lat_c['fps']:.1f}  ({sp:.3f}x)")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print(f"[+compile     ] FAILED -> {msg}")
        out["configs"]["compile"] = {"error": msg}

    # --- +compile+amp ---
    try:
        cam = AutocastWrapper(compile_model(_load_model(model_name)), dtype=torch.float16)
        lat_ca = _bench(cam, x)
        out["configs"]["compile_amp"] = {"lat": lat_ca}
        sp = lat_base["mean_ms"] / lat_ca["mean_ms"]
        print(f"[+compile+amp ] mean={lat_ca['mean_ms']:.2f}ms p95={lat_ca['p95']:.2f}ms "
              f"fps={lat_ca['fps']:.1f}  ({sp:.3f}x)")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print(f"[+compile+amp ] FAILED -> {msg}")
        out["configs"]["compile_amp"] = {"error": msg}

    if run_map:
        _validate_map(model_name, out)
    return out


def _validate_map(model_name, out):
    print("[mAP] evaluating (2000-image subset) - this is slow...")
    map_base = _maybe_map(_load_model(model_name))
    out["configs"]["baseline_fp32"]["mAP"] = map_base
    print(f"[mAP] baseline fp32: {map_base:.4f}")

    try:
        cm = compile_model(_load_model(model_name))
        map_c = _maybe_map(cm)
        drop = map_base - map_c
        flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
        out["configs"]["compile"]["mAP"] = map_c
        print(f"[mAP] +compile    : {map_c:.4f}  (drop {drop:+.4f}){flag}")
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc()

    try:
        cam = AutocastWrapper(compile_model(_load_model(model_name)), dtype=torch.float16)
        map_ca = _maybe_map(cam)
        drop = map_base - map_ca
        flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
        out["configs"]["compile_amp"]["mAP"] = map_ca
        print(f"[mAP] +compile+amp: {map_ca:.4f}  (drop {drop:+.4f}){flag}")
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc()


def main(argv):
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - torch.compile reduce-overhead needs a GPU; "
              "numbers not comparable.")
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
