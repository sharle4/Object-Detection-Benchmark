"""DAMO-YOLO-M optimization pipeline — S3 phase.

Optimizations applied (in order):
  1. torch.compile    — TorchInductor (mode="reduce-overhead" -> "default" ->
                        eager), applied FIRST.
                        Rationale: DAMO-YOLO's profile shows ~32.9% CPU launch
                        overhead and a large run-to-run variance (std ~5.30 ms),
                        both symptoms of a heterogeneous MAE-NAS (TinyNASL35)
                        backbone whose many differently-shaped kernels stall the
                        CPU launcher. reduce-overhead's CUDA Graphs target exactly
                        that launch overhead; if the in-forward GFL decode / NMS
                        breaks capture it falls back to default (Inductor fusion)
                        then eager. The landed path is recorded as `compile_mode`.
                        Library: torch.compile(backend="inductor")
  2. Conv+BN fusion   — folds BatchNorm into Conv weights algebraically on the
                        base model. Eliminates cudnn_batch_norm (the #2 kernel in
                        the DAMO profile); the compiled graph is rebuilt over the
                        fused modules.
                        Library: torch.nn.utils.fusion.fuse_conv_bn_eval
  3. AMP FP16         — runs Conv2d/Linear in FP16 via torch.autocast.
                        Affected ops: cudnn_convolution -> Tensor Cores.
                        Library: torch.cuda.amp.autocast (torch.autocast)

IMPORTANT (Phase 0 Q4): the MAE-NAS backbone + GFL head may carry dynamic shapes
/ data-dependent control flow that TorchInductor cannot trace. Per spec, a
torch.compile failure is CAUGHT, its reason logged to the JSON
(`compile_fallback_reason`), and the pipeline CONTINUES with the un-compiled
model. A compile failure is never fatal.

Hardware: NVIDIA T4. Batch=1. FP32 input -> optimized forward -> FP32 output.

Run from the repo root (Colab):
    python -m optim.yolox_v7_damo.damo_yolo_m.optimize
"""
from __future__ import annotations

import json
import random
import shutil
import traceback
from pathlib import Path

import numpy as np
import torch

from utils.loop_bench import benchmark_inference
from utils.coco_eval import evaluate_map
from models.yolo_x_v7_damo._yolo_coco_dataset import get_coco_val_subset_yolo
from models.yolo_x_v7_damo.damo_yolo_m.load import MODEL_ID, load_model
from models.yolo_x_v7_damo.damo_yolo_m.bench import damo_yolo_adapter
from optim.yolox_v7_damo.shared import AMPWrapper, count_fused_pairs, fuse_conv_bn
from optim.yolox_v7_damo.shared.compile_util import attempt_compile, compile_stage_meta
from optim.yolox_v7_damo.shared.tensorrt_wrapper import TensorRTWrapper
from optim.yolox_v7_damo.shared.stage_profiler import (
    profile_stage_ops, profile_trt_stage_ops, compute_speedup_factors,
    build_sequential_latency_table)

OUT_NAME = "damo_yolo_m"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized"
BASELINE_JSON = PROJECT_ROOT / "results" / "yolox_v7_damo" / f"{OUT_NAME}.json"
LOAD_PY = PROJECT_ROOT / "models" / "yolo_x_v7_damo" / OUT_NAME / "load.py"
ENGINE_CACHE = RESULTS_DIR / OUT_NAME / "engine_fp16.trt"
OWNER       = "jesussebastian"
STAGE_DIR   = RESULTS_DIR / OUT_NAME           # per-model stage_ops/ + factors live here
STAGE_NAMES = ['baseline', 'torch_compile', 'conv_bn_fusion', 'amp_fp16', 'tensorrt_fp16']
GLOBAL_FALLBACK = False  # YOLOv7/v7x are flat nn.Sequential -> tag every leaf globally

# DAMO-YOLO preprocessing: RGB kept in [0, 255], no mean/std — matches bench.py.
PREPROC = dict(channel_order="rgb", scale=1.0)

_COMPILE_NOTE = ("TorchInductor codegens fused Triton kernels for adjacent "
                 "elementwise ops; set TORCH_COMPILE_DEBUG=1 to dump the fusion list.")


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


def _tensorrt_stage(x, ds, adapter, can_eval_map: bool) -> dict:
    """Final stage: build a TensorRT FP16 engine from a PRISTINE baseline and bench it.

    Flag-2 rationale (elementary-brick level): TensorRT must build from a clean FP32
    graph, NOT the object the earlier stages produced. By this point the baseline has
    been Conv+BN-folded IN PLACE by fuse_conv_bn (every BatchNorm folded into its Conv
    and replaced by nn.Identity) and/or wrapped in AMPWrapper / torch.compile, so the
    canonical `Conv -> BN -> activation` pattern is gone or hidden. Re-calling
    load_model() returns a fresh FP32 graph rebuilt from the cached checkpoint, which
    is exactly what TensorRT's pattern matcher needs to detect Conv+BN+activation and
    fuse each into one tactic-tuned FP16 myelin kernel (TRT does its OWN BN fold and
    per-layer precision selection; PyTorch-side optimizations would only hide it).

    Any build/run error is caught: the full traceback is stored (status="failed",
    failure_reason=<tb>) and the pipeline continues so the other models still run.
    """
    try:
        fresh = load_model()  # pristine FP32 graph; checkpoint is already cached
        # ---- THE one change that makes DAMO exportable -----------------------------
        # DAMO's ZeroHead.forward_eval, with head.nms=True (the default), runs the GFL
        # decode + multi-class NMS in-forward and returns a `BoxList` (a custom DAMO
        # object). The TorchScript ONNX tracer cannot flatten that as a graph output
        # ("Only tuples, lists and Variables are supported ... received ... BoxList"),
        # which is the exact RuntimeError that aborted every prior DAMO TRT build at
        # torch.onnx.export. Setting head.nms=False — the same toggle DAMO's own
        # tools/converter.py flips before export — makes forward_eval return early on
        # the raw, already-decoded tensors `return cls_scores, bbox_preds`
        # (cls_scores (B,A,80), bbox_preds (B,A,4) xyxy-canvas, post-distance2bbox).
        # Those are plain tensors → ONNX exports cleanly → the FP16 engine builds, and
        # the engine reproduces them as two output tensors. NMS doesn't disappear; it
        # just moves OUT of the graph into the adapter (torchvision), exactly as it
        # already is for the YOLOX engines. (cls_scores, bbox_preds) is also precisely
        # the tuple damo_yolo_adapter's first branch consumes, so the engine's output
        # feeds mAP too — see can_eval_map=True at the call site.
        fresh.head.nms = False
        trt_model = TensorRTWrapper(
            fresh, x, precision="fp16",
            engine_cache_path=ENGINE_CACHE, invalidate_if_newer_than=LOAD_PY,
        )
        lat = benchmark_inference(trt_model, x, n_warmup=50, n_iters=1000)
        # TRT-native per-op profiling (trt.IProfiler): decomposes the fused engine into
        # real per-op rows that JOIN the baseline in compute_speedup_factors. Degrades
        # to the TRT_fused_engine placeholder if tensorrt/IProfiler is unavailable.
        profile_trt_stage_ops(trt_model, x, STAGE_DIR, stage_name="tensorrt_fp16",
                              total_mean_ms=lat["mean_ms"])
    except Exception:  # noqa: BLE001 -- never abort the pipeline
        tb = traceback.format_exc()
        print("[tensorrt_fp16]   BUILD/RUN FAILED:")
        print(tb)
        profile_stage_ops(None, None, "tensorrt_fp16", STAGE_DIR,
                          is_tensorrt=True, total_mean_ms=0.0)
        return _stage(
            "tensorrt_fp16", "torch.onnx.export + TensorRT FP16 engine build",
            "engine build/run failed; no elementary op changed",
            {"mean_ms": None, "std_ms": None, "fps": None},
            mAP=None, status="failed", failure_reason=tb,
            engine_build_time_s=None, engine_cache_hit=False,
            mAP_status="failed_runtime_error",
        )

    # mAP only where the raw engine output matches the structure the imported adapter
    # expects (YOLOX = single tensor). For tuple/BoxList models the engine cannot
    # reproduce that structure, so mAP is null and mAP_status records WHY.
    if can_eval_map:
        m = _safe_map(trt_model, ds, adapter)
        if isinstance(m, dict):
            mAP, mAP_status = m["mAP"], "ok"
            print(f"[tensorrt_fp16]   mAP {m['mAP']:.4f}")
        else:
            mAP, mAP_status = None, "failed_runtime_error"
    else:
        mAP, mAP_status = None, "skipped_output_format_mismatch"

    print(f"[tensorrt_fp16]   {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS  "
          f"[{trt_model.backend}, build {trt_model.engine_build_time_s:.1f}s, "
          f"cache_hit={trt_model.engine_cache_hit}]")
    return _stage(
        "tensorrt_fp16", "torch.onnx.export + TensorRT FP16 engine build",
        "all Conv2d -> per-shape tactic-tuned kernels; Conv+BN+act -> one fused myelin "
        "kernel; FP16 Tensor-Core layers w/ FP32 fallback; whole graph -> one engine "
        "launch (per-kernel CPU launch overhead -> ~0)",
        lat, mAP=mAP, status="ok",
        engine_build_time_s=round(trt_model.engine_build_time_s, 3),
        engine_cache_hit=trt_model.engine_cache_hit, mAP_status=mAP_status,
    )


def main() -> dict:
    _seed_all(42)
    gpu = _gpu_name()

    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640, **PREPROC)
    x = ds[0][0].unsqueeze(0)

    stages: list[dict] = []
    compile_reason = None  # populated if torch.compile cannot trace the NAS graph

    # ----- Stage 0: baseline ---------------------------------------------------
    base = load_model()  # also puts VENDOR on sys.path (needed by the adapter)
    x = x.to(next(base.parameters()).device)
    lat = benchmark_inference(base, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "baseline", "none", "none", lat,
        mAP="not_measured (see results/yolo/%s.json for the FP32 baseline mAP)" % OUT_NAME,
    ))
    print(f"[baseline]        {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS  (std {lat['std_ms']:.2f} ms)")
    profile_stage_ops(base, x, "baseline", STAGE_DIR,
                      use_global_fallback=GLOBAL_FALLBACK, total_mean_ms=lat["mean_ms"])

    # ----- Stage 1: torch.compile (FIRST — tackle the launch overhead) ---------
    # reduce-overhead first (CUDA-graph launch-overhead collapse, the priority fix
    # for DAMO's ~33% launch overhead), falling back to default (Inductor fusion)
    # then eager. compile_mode records which path landed.
    handle, lat, mode_used, compile_reason = attempt_compile(base, x)
    compile_ok = mode_used != "eager_fallback"
    meta = compile_stage_meta(mode_used, compile_reason)
    stages.append(_stage(
        "torch_compile", meta["opt_applied"], meta["elementary_op_changed"], lat,
        compile_mode=meta["compile_mode"],
        compile_fallback_reason=meta["compile_fallback_reason"],
        note=_COMPILE_NOTE if compile_ok else None,
    ))
    print(f"[torch_compile]   {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS  "
          f"(mode={mode_used})")
    profile_stage_ops(handle, x, "torch_compile", STAGE_DIR,
                      use_global_fallback=GLOBAL_FALLBACK, total_mean_ms=lat["mean_ms"])

    # ----- Stage 2: Conv+BN fusion (on the base model) -------------------------
    # Fold BN into Conv on the underlying base module. If compile succeeded, the
    # compiled graph was built over the un-fused modules, so we rebuild it over
    # the fused ones (Dynamo would otherwise keep using the stale compiled code).
    n_pairs = count_fused_pairs(base)
    fuse_conv_bn(base)
    if compile_ok:
        model_after, lat, mode2, reason2 = attempt_compile(base, x)
        if mode2 == "eager_fallback":    # recompile of the fused graph failed
            compile_ok = False
            compile_reason = reason2
    else:
        model_after = base
        lat = benchmark_inference(base, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "conv_bn_fusion", "fuse_conv_bn_eval",
        "cudnn_batch_norm eliminated; cudnn_convolution weights absorbed BN params",
        lat, n_pairs_fused=n_pairs,
    ))
    print(f"[conv_bn_fusion]  {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS  ({n_pairs} pairs)")
    profile_stage_ops(model_after, x, "conv_bn_fusion", STAGE_DIR,
                      use_global_fallback=GLOBAL_FALLBACK, total_mean_ms=lat["mean_ms"])

    # ----- Stage 3: AMP FP16 (on top of compile + fusion) ----------------------
    final_model = AMPWrapper(model_after)
    lat = benchmark_inference(final_model, x, n_warmup=50, n_iters=1000)
    stages.append(_stage(
        "amp_fp16", "torch.autocast(cuda, float16)",
        "cudnn_convolution dispatched to FP16 Tensor-Core kernels",
        lat,
    ))
    print(f"[amp_fp16]        {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")
    profile_stage_ops(final_model, x, "amp_fp16", STAGE_DIR,
                      use_global_fallback=GLOBAL_FALLBACK, total_mean_ms=lat["mean_ms"])

    # ----- mAP once on the fully optimized model -------------------------------
    mAP = _safe_map(final_model, ds, damo_yolo_adapter)
    if isinstance(mAP, dict):
        stages[-1]["mAP"] = mAP["mAP"]
        print(f"[mAP final]       {mAP['mAP']:.4f}")
    else:
        stages[-1]["mAP"] = mAP

    # TensorRT FP16 -- NEW final stage, built from a FRESH load_model(): `base` above
    # was Conv+BN-folded IN PLACE by fuse_conv_bn AND wrapped by torch.compile, so we
    # reload to give TRT a pristine FP32 graph for its own Conv+BN+activation fusion.
    # can_eval_map=True: _tensorrt_stage sets head.nms=False, so the engine emits the
    # raw (cls_scores, bbox_preds) tuple (NMS now lives in damo_yolo_adapter via
    # torchvision, exactly like the YOLOX engines) -- a structure the adapter accepts,
    # so the engine's mAP is measured rather than skipped. Any eval error still
    # degrades gracefully (mAP_status="failed_runtime_error"). See _tensorrt_stage.
    stages.append(_tensorrt_stage(x, ds, damo_yolo_adapter, can_eval_map=True))

    # ---- per-op multiplication factors across all stages + bundle for the zip
    # cell (it walks outputs/jesussebastian/ recursively). compute_speedup_factors
    # reads every stage_ops/<stage>_ops.csv written above and joins them on op_type.
    factors_csv = compute_speedup_factors(OUT_NAME, STAGE_NAMES, STAGE_DIR)
    _deliver = PROJECT_ROOT / "outputs" / OWNER / OUT_NAME / "results"
    _deliver.mkdir(parents=True, exist_ok=True)
    shutil.copy2(factors_csv, _deliver / "op_speedup_factors.csv")
    print(f"copied op_speedup_factors.csv -> {_deliver}")
    # Sequential per-op latency table (vs-baseline AND vs-previous-stage factors,
    # every cell a number or an explicit sentinel) — bundled for the zip too.
    seq_csv = build_sequential_latency_table(OUT_NAME, STAGE_NAMES, STAGE_DIR)
    shutil.copy2(seq_csv, _deliver / "op_latency_sequential.csv")
    print(f"copied op_latency_sequential.csv -> {_deliver}")

    result = {
        "model": OUT_NAME, "gpu": gpu, "device": lat["device"],
        "n_iters": lat["n_iters"],
        "compile_ok": compile_ok,
        "compile_fallback_reason": compile_reason,
        "optimizations": stages,
    }
    _attach_map_delta(result, mAP)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{OUT_NAME}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")
    return result


if __name__ == "__main__":
    main()
