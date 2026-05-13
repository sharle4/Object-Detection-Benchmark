"""Shared benchmark runner for DETR-family baselines.

Implements the mandatory protocol:
  - Latency on a single fixed image (n_warmup=50, n_iters=1000) via
    utils.loop_bench.benchmark_inference (torch.cuda.Event + synchronize,
    torch.inference_mode).
  - mAP@[0.5:0.95] on the team-shared 2000-image COCO val2017 subset via
    utils.coco_eval.evaluate_map(detr_adapter).
  - Writes results/distill/<model>.json and appends to
    results/distill/baseline_log.txt.

All five DETR-family models share this code path: HF DETR / Deformable DETR /
Conditional DETR / DAB-DETR use it directly; DN-DETR uses it after the
_DnDetrHFShim wrapper applied in its load.py.
"""
from __future__ import annotations
import gc
import json
import random
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from utils.loop_bench import benchmark_inference
from utils.coco_loader import get_coco_val_subset, get_fixed_image
from utils.coco_eval import evaluate_map, detr_adapter

N_WARMUP = 50
N_ITERS = 1000
N_IMAGES = 2000
SEED = 42

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "distill"
LOG_FILE = RESULTS_DIR / "baseline_log.txt"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)


def run_bench(model_name: str, load_model: Callable[[], torch.nn.Module]) -> Optional[dict]:
    """Run latency + mAP for one model. Returns the result dict, or None on failure.

    On failure, the traceback is appended to baseline_log.txt and no JSON is written
    (so a stale JSON cannot mask a failed run).
    """
    model = None
    ts = _now_iso()
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        _log(f"=== {ts}  model={model_name} ===")
        _seed_all(SEED)

        model = load_model()
        params_M = sum(p.numel() for p in model.parameters()) / 1e6
        _log(f"params: {params_M:.1f}M")

        fixed = get_fixed_image()
        lat = benchmark_inference(model, fixed, n_warmup=N_WARMUP, n_iters=N_ITERS)
        _log(
            f"latency: mean={lat['mean_ms']:.2f}ms std={lat['std_ms']:.2f}ms "
            f"p50={lat['p50']:.2f}ms p95={lat['p95']:.2f}ms p99={lat['p99']:.2f}ms "
            f"fps={lat['fps']:.2f} (n_iters={lat['n_iters']}, device={lat['device']})"
        )

        ds = get_coco_val_subset(n_images=N_IMAGES)
        m = evaluate_map(model, ds, output_adapter=detr_adapter)
        _log(
            f"mAP: {m['mAP']:.3f}  mAP_50: {m['mAP_50']:.3f}  mAP_75: {m['mAP_75']:.3f}  "
            f"n_predictions: {m['n_predictions']}"
        )

        result = {
            "model": model_name,
            "params_M": float(params_M),
            "mAP": m["mAP"],
            "mAP_50": m["mAP_50"],
            "mAP_75": m["mAP_75"],
            "mAP_small": m["mAP_small"],
            "mAP_medium": m["mAP_medium"],
            "mAP_large": m["mAP_large"],
            "n_predictions": m["n_predictions"],
            "latency_mean_ms": lat["mean_ms"],
            "latency_std_ms": lat["std_ms"],
            "latency_p50_ms": lat["p50"],
            "latency_p95_ms": lat["p95"],
            "latency_p99_ms": lat["p99"],
            "fps": lat["fps"],
            "n_iters": lat["n_iters"],
            "device": lat["device"],
            "timestamp": ts,
        }

        out_path = RESULTS_DIR / f"{model_name}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        _log(f"wrote {out_path}")
        return result

    except Exception:
        _log(f"FAILED model={model_name}")
        _log(traceback.format_exc())
        return None

    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
