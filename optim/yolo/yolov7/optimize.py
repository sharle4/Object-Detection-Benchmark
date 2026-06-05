"""YOLOv7 optimization pipeline — S3 phase.

Optimizations applied (in order):
  1. AMP FP16         — runs Conv2d/Linear in FP16 via torch.autocast.
                        Affected ops: cudnn_convolution -> uses Tensor Cores.
                        Library: torch.cuda.amp.autocast (torch.autocast)
  2. torch.compile    — TorchInductor backend. Traces the forward into an FX
                        graph and codegens fused Triton kernels, folding chains
                        of adjacent elementwise ops (SiLU, add_, concat, slice)
                        into single kernels — fewer launches, fewer memory
                        round-trips for the feature maps between ops.
                        Library: torch.compile(backend="inductor")

NO Conv+BN fusion stage. YOLOv7's load.py already calls `model.fuse()`, which
does BOTH RepConv reparameterization (collapsing the training-time parallel
3x3/1x1/identity branches into one 3x3 conv) AND the standard Conv+BN fold. So
there is no BatchNorm left to fuse (it is not even in the top-5 kernels), and we
must NOT call reparameterize()/fuse() again — doing so would double-fuse a
deploy graph. Confirmed in Phase 0 (Q3).

Hardware: NVIDIA T4. Batch=1. FP32 input -> optimized forward -> FP32 output.

Run from the repo root (Colab):
    python -m optim.yolo.yolov7.optimize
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
from models.yolo.yolov7.load import MODEL_ID, load_model
from models.yolo.yolov7.bench import yolov7_adapter
from optim.yolo.shared import AMPWrapper

OUT_NAME = "yolov7"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolo" / "optimized"
BASELINE_JSON = PROJECT_ROOT / "results" / "yolo" / f"{OUT_NAME}.json"

# YOLOv7 preprocessing: RGB scaled to [0, 1] (model does img.float()/255 itself in
# the reference repo; here the dataset does it) — matches bench.py defaults.
PREPROC = dict(channel_order="rgb", scale=1.0 / 255.0)

# TorchInductor fuses these elementary ops; exact per-run list is dumped with
# TORCH_COMPILE_DEBUG=1 (search the generated output_code.py for `@triton.jit`).
_COMPILE_NOTE = ("TorchInductor codegens fused Triton kernels for adjacent "
                 "elementwise ops (SiLU, add_, concat, slice). Set "
                 "TORCH_COMPILE_DEBUG=1 to dump the exact fusion list.")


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

    # ----- Stage 0: baseline (already RepConv + Conv/BN fused at load) ----------
    model = load_model()
    x = x.to(next(model.parameters()).device)
    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "baseline", "none",
        "none (RepConv + Conv/BN already fused in load_model via model.fuse())",
        lat, mAP="not_measured (see results/yolo/%s.json for the FP32 baseline mAP)" % OUT_NAME,
    ))
    print(f"[baseline]        {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")

    # ----- Stage 1: AMP FP16 ---------------------------------------------------
    amp_model = AMPWrapper(model)
    lat = benchmark_inference(amp_model, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "amp_fp16", "torch.autocast(cuda, float16)",
        "cudnn_convolution dispatched to FP16 Tensor-Core kernels",
        lat,
    ))
    print(f"[amp_fp16]        {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")

    # ----- Stage 2: torch.compile (TorchInductor) ------------------------------
    # Compile the AMP model so the autocast region is part of the traced graph.
    # The 50 warmup iters in benchmark_inference absorb the one-time compilation.
    final_model = amp_model
    try:
        compiled = torch.compile(amp_model, backend="inductor")
        lat = benchmark_inference(compiled, x, n_warmup=50, n_iters=1000)
        stages.append(_stage(
            "torch_compile", "torch.compile(backend=inductor)",
            "adjacent elementwise ops fused into single Triton kernels",
            lat, note=_COMPILE_NOTE,
        ))
        final_model = compiled
        print(f"[torch_compile]   {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")
    except Exception as e:  # noqa: BLE001 — keep AMP model as final on compile failure
        stages.append(_stage(
            "torch_compile", "torch.compile (FAILED)",
            "compile failed; AMP model kept as final", lat,
            compile_fallback_reason=repr(e),
        ))
        print(f"[torch_compile]   FAILED ({e!r}); keeping AMP model as final")

    # ----- mAP once on the fully optimized model -------------------------------
    mAP = _safe_map(final_model, ds, yolov7_adapter)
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
