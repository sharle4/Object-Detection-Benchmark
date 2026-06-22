"""Shared helpers for the per-technique Colab verifiers (#5/#6/#8).

Each verifier benches a handful of op_configs configs with the Part 1 protocol
(50 warmup + 1000 iters, torch.cuda.Event) on the shared report-protocol input
(op_configs.get_input, 640x640), so verifier numbers and matrix numbers agree.
mAP (--map) uses the team 2000-image subset; lossy configs accept <= 0.3 drop.

torch / utils imports are lazy: importing this module needs neither, so it
py_compiles locally (the local bar for torch modules).
"""
from __future__ import annotations

MAP_DROP_TOL = 0.3  # accept up to this absolute mAP drop vs FP32 baseline


def bench_configs(model_name: str, configs, x):
    """[(config, lat_dict_or_None, notes)] — failures recorded, never raised."""
    from utils.loop_bench import benchmark_inference

    from optim.detr_acceleration.op_configs import build_config_model

    out = []
    for config in configs:
        try:
            bm, _prec, _opt, notes = build_config_model(model_name, config, x)
            lat = benchmark_inference(bm, x, n_warmup=50, n_iters=1000)
            out.append((config, lat, notes))
            del bm
        except Exception as e:  # noqa: BLE001 — record, keep going
            import traceback

            traceback.print_exc()
            out.append((config, None, f"FAILED: {type(e).__name__}: {e}"))
        _cuda_gc()
    return out


def _cuda_gc():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def print_table(results):
    """Aligned per-config table with speedup vs the in-session baseline."""
    base = next((lat for c, lat, _ in results if c == "baseline" and lat), None)
    for config, lat, notes in results:
        if lat is None:
            print(f"  {config:24s} FAILED - {notes}")
            continue
        sp = f"{base['p50'] / lat['p50']:.3f}x" if base else "n/a"
        print(f"  {config:24s} p50={lat['p50']:7.2f}ms p95={lat['p95']:7.2f}ms "
              f"fps={lat['fps']:6.1f}  ({sp} vs baseline)")


def map_for_config(model_name: str, config: str, x):
    """mAP of one built config on the team 2000-image subset (slow)."""
    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    from optim.detr_acceleration.op_configs import build_config_model

    bm = build_config_model(model_name, config, x)[0]
    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(bm, ds, output_adapter=detr_adapter)["mAP"]


def report_map(model_name: str, x, configs):
    """Print baseline mAP and per-config drops; flag drops > MAP_DROP_TOL."""
    print("[mAP] evaluating (2000-image subset) - slow...")
    base = map_for_config(model_name, "baseline", x)
    print(f"[mAP] baseline: {base:.4f}")
    for config in configs:
        try:
            m = map_for_config(model_name, config, x)
            drop = base - m
            flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
            print(f"[mAP] {config}: {m:.4f}  (drop {drop:+.4f}){flag}")
        except Exception:  # noqa: BLE001
            import traceback

            traceback.print_exc()
