"""YOLOX-x optimization pipeline — S3 phase.

Optimizations applied (in order):
  1. Conv+BN fusion   — folds BatchNorm into Conv weights algebraically.
                        Affected ops: cudnn_batch_norm (eliminated),
                        cudnn_convolution (weight/bias modified).
                        Library: torch.nn.utils.fusion.fuse_conv_bn_eval
  2. AMP FP16         — runs Conv2d/Linear in FP16 via torch.autocast.
                        Affected ops: cudnn_convolution -> uses Tensor Cores.
                        Library: torch.cuda.amp.autocast (torch.autocast)

No CUDA Graphs: YOLOX-x's CPU launch overhead is only ~3.1% — it is almost
entirely GPU-compute bound. At ~99M params the per-kernel launch cost is dwarfed
by the conv compute, so Conv+BN fusion and (especially) FP16 Tensor-Core AMP are
the highest-return optimizations.

Hardware: NVIDIA T4. Batch=1. FP32 input -> optimized forward -> FP32 output.

Run from the repo root (Colab):
    python -m optim.yolo.yolox_x.optimize
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from utils.loop_bench import benchmark_inference
from utils.coco_eval import evaluate_map
from models.yolo._yolo_coco_dataset import get_coco_val_subset_yolo
from models.yolo.yolox_x.load import MODEL_ID, load_model
from models.yolo.yolox_x.bench import yolox_adapter
from optim.yolo.shared import AMPWrapper, count_fused_pairs, fuse_conv_bn

OUT_NAME = "yolox_x"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolo" / "optimized"
BASELINE_JSON = PROJECT_ROOT / "results" / "yolo" / f"{OUT_NAME}.json"

# YOLOX preprocessing for the COCO subset (BGR, kept in [0, 255]) — matches bench.py.
PREPROC = dict(channel_order="bgr", scale=1.0)


def _seed_all(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _stage(stage, opt_applied, elementary_op_changed, lat, mAP="not_measured", **extra) -> dict:
    rec = {
        "stage": stage, "opt_applied": opt_applied,
        "elementary_op_changed": elementary_op_changed,
        "mean_ms": lat["mean_ms"], "std_ms": lat["std_ms"],
        "fps": lat["fps"], "mAP": mAP,
    }
    rec.update(extra)
    return rec


def _safe_map(model, ds, adapter):
    try:
        return evaluate_map(model, ds, output_adapter=adapter)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: mAP evaluation failed: {e!r}")
        return f"eval_failed: {e!r}"


def _attach_map_delta(result: dict, optimized_map) -> None:
    if not isinstance(optimized_map, dict) or not BASELINE_JSON.exists():
        result["mAP_check"] = "baseline mAP unavailable; delta not computed"
        return
    try:
        base = json.loads(BASELINE_JSON.read_text()).get("mAP")
    except Exception:  # noqa: BLE001
        result["mAP_check"] = "could not read baseline mAP"
        return
    if base is None:
        result["mAP_check"] = "baseline JSON has no mAP field"
        return
    delta = optimized_map["mAP"] - base
    result["mAP_baseline"] = base
    result["mAP_optimized"] = optimized_map["mAP"]
    result["mAP_delta"] = delta
    if delta < -0.005:
        result["mAP_warning"] = f"mAP dropped {abs(delta) * 100:.2f} points vs FP32 baseline (>0.5)"


def main() -> dict:
    _seed_all(42)
    gpu = _gpu_name()

    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640, **PREPROC)
    x = ds[0][0].unsqueeze(0)

    stages: list[dict] = []

    # ----- Stage 0: baseline ---------------------------------------------------
    model = load_model()
    x = x.to(next(model.parameters()).device)
    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "baseline", "none", "none", lat,
        mAP="not_measured (see results/yolo/%s.json for the FP32 baseline mAP)" % OUT_NAME,
    ))
    print(f"[baseline]        {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")

    # ----- Stage 1: Conv+BN fusion --------------------------------------------
    n_pairs = count_fused_pairs(model)
    fuse_conv_bn(model)
    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "conv_bn_fusion", "fuse_conv_bn_eval",
        "cudnn_batch_norm eliminated; cudnn_convolution weights absorbed BN params",
        lat, n_pairs_fused=n_pairs,
    ))
    print(f"[conv_bn_fusion]  {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS  ({n_pairs} pairs)")

    # ----- Stage 2: AMP FP16 ---------------------------------------------------
    final_model = AMPWrapper(model)
    lat = benchmark_inference(final_model, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "amp_fp16", "torch.autocast(cuda, float16)",
        "cudnn_convolution dispatched to FP16 Tensor-Core kernels",
        lat,
    ))
    print(f"[amp_fp16]        {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")

    # ----- mAP once on the fully optimized model -------------------------------
    mAP = _safe_map(final_model, ds, yolox_adapter)
    if isinstance(mAP, dict):
        stages[-1]["mAP"] = mAP["mAP"]
        print(f"[mAP final]       {mAP['mAP']:.4f}")
    else:
        stages[-1]["mAP"] = mAP

    result = {
        "model": OUT_NAME, "gpu": gpu, "device": lat["device"],
        "n_iters": lat["n_iters"], "optimizations": stages,
    }
    _attach_map_delta(result, mAP)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{OUT_NAME}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")
    return result


if __name__ == "__main__":
    main()
