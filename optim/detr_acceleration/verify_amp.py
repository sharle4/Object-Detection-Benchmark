"""Colab verifier for FP16 AMP on a real DETR-family model.

Benchmarks three configs with the Part 1 protocol (50 warmup + 1000 iters,
torch.cuda.Event): baseline FP32, autocast FP16, static half(). Reports the
autocast FP16/FP32 op split (which ops stay FP32) and, with --map, the mAP of
each config (flagging a drop > 0.3 vs the FP32 baseline).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_amp detr_r50
    python -m optim.detr_acceleration.verify_amp detr_r50 --map
"""
from __future__ import annotations

import importlib
import sys

import torch

from optim.detr_acceleration.amp_fp16 import (
    AutocastWrapper,
    capture_activation_dtypes,
    convert_to_half,
    summarize_dtype_split,
)

MAP_DROP_TOL = 0.3  # accept up to this absolute mAP drop vs FP32 baseline


def _load_model(model_name: str) -> torch.nn.Module:
    return importlib.import_module(f"models.detr.{model_name}.load").load_model()


def _get_input(size: int = 640):
    # 640x640 = the Part 1 / report protocol (Section 2). get_fixed_image is
    # DETR-preprocessed to 800x1067, so resize to square to match Table 8.
    import torch.nn.functional as F

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from utils.coco_loader import get_fixed_image

        x = get_fixed_image().to(dev)
        if tuple(x.shape[-2:]) != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return x, f"get_fixed_image resized to {size}x{size}"
    except Exception as e:  # noqa: BLE001
        print(f"[input] get_fixed_image unavailable ({e!r}); using random {size}x{size}")
        return torch.randn(1, 3, size, size, device=dev), f"random {size}x{size}"


def _bench(model, x):
    from utils.loop_bench import benchmark_inference

    return benchmark_inference(model, x, n_warmup=50, n_iters=1000)


def _maybe_map(model):
    """mAP on the team's 2000-image subset, same call as _bench_common."""
    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(model, ds, output_adapter=detr_adapter)["mAP"]


def verify(model_name: str, run_map: bool = False) -> dict:
    print(f"\n========== {model_name}  (AMP FP16) ==========")
    x, src = _get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}  device={x.device}")
    out = {"model": model_name, "input_source": src, "configs": {}}

    # --- baseline FP32 ---
    m = _load_model(model_name)
    lat_base = _bench(m, x)
    out["configs"]["baseline_fp32"] = {"lat": lat_base}
    print(f"[baseline fp32] mean={lat_base['mean_ms']:.2f}ms p95={lat_base['p95']:.2f}ms "
          f"fps={lat_base['fps']:.1f}")

    # --- autocast FP16 (weights FP32, activations cast) ---
    try:
        split = summarize_dtype_split(capture_activation_dtypes(m, x, autocast=True))
        wrapped = AutocastWrapper(m, dtype=torch.float16)
        lat_ac = _bench(wrapped, x)
        out["configs"]["autocast_fp16"] = {"lat": lat_ac, "dtype_split": split}
        sp = lat_base["mean_ms"] / lat_ac["mean_ms"]
        print(f"[autocast fp16] mean={lat_ac['mean_ms']:.2f}ms p95={lat_ac['p95']:.2f}ms "
              f"fps={lat_ac['fps']:.1f}  ({sp:.3f}x)  op dtype split={split}")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print(f"[autocast fp16] FAILED -> {msg}")
        out["configs"]["autocast_fp16"] = {"error": msg}

    # --- static half() (fresh model; half() mutates in place) ---
    # EXPECTED to fail on DETR-family variants: model.half() casts parameters but
    # not the fp32 tensors built at runtime (sinusoidal pos-embeddings, reference
    # points via arange/exp), so a fp32 tensor meets a Half Linear -> dtype clash.
    # Autocast handles this per-op; static half() does not. Recorded, not fatal.
    try:
        mh = convert_to_half(_load_model(model_name))
        xh = x.half()
        lat_half = _bench(mh, xh)
        out["configs"]["half_fp16"] = {"lat": lat_half}
        sp = lat_base["mean_ms"] / lat_half["mean_ms"]
        print(f"[static half ] mean={lat_half['mean_ms']:.2f}ms p95={lat_half['p95']:.2f}ms "
              f"fps={lat_half['fps']:.1f}  ({sp:.3f}x)")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        note = ("static half() unsupported on DETR-family: model.half() misses "
                "runtime-created fp32 tensors (pos-embed / reference points) -> "
                "Float/Half mismatch; use autocast.")
        print(f"[static half ] FAILED -> {msg}")
        print(f"               {note}")
        out["configs"]["half_fp16"] = {"error": msg, "note": note}

    if run_map:
        _validate_map(model_name, out)
    return out


def _validate_map(model_name, out):
    print("[mAP] evaluating (2000-image subset) - this is slow...")
    map_base = _maybe_map(_load_model(model_name))
    out["configs"]["baseline_fp32"]["mAP"] = map_base
    print(f"[mAP] baseline fp32: {map_base:.4f}")

    # autocast mAP: AutocastWrapper is a forward shim, but evaluate_map/detr_adapter
    # call model(pixel_values=...). Wrap to keep the autocast context.
    try:
        ac = AutocastWrapper(_load_model(model_name), dtype=torch.float16)
        map_ac = _maybe_map(ac)
        drop = map_base - map_ac
        flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
        out["configs"]["autocast_fp16"]["mAP"] = map_ac
        print(f"[mAP] autocast fp16: {map_ac:.4f}  (drop {drop:+.4f}){flag}")
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc()

    try:
        mh = convert_to_half(_load_model(model_name))
        map_half = _maybe_map(mh)
        drop = map_base - map_half
        flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
        out["configs"]["half_fp16"]["mAP"] = map_half
        print(f"[mAP] static half : {map_half:.4f}  (drop {drop:+.4f}){flag}")
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc()


def main(argv):
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - FP16 paths need a GPU; numbers not comparable.")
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
