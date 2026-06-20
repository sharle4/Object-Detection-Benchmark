"""run_all.py — full pipeline for all six models.

For each model:
  1. export_to_onnx()          graph prep + simplify + EfficientNMS splice
  2. build_tensorrt_engine()   FP16 (and optionally INT8) with timing cache
  3. benchmark_engine()        with and without CUDA Graph
  4. validate_accuracy()       in-engine mAP on the 2000-image subset;
                               if FP16 drop > 0.3 %, rebuild with per-layer
                               FP32 fallback on sensitive layers and re-check.

Usage:
  python -m yolo_trt.run_all --models yolov8s yolov11s --map
  python -m yolo_trt.run_all --int8            # adds INT8+graph variant
"""
from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

from . import config as C
from .benchmark import benchmark_engine
from .onnx_export import export_to_onnx
from .trt_build import build_tensorrt_engine, make_int8_calibrator
from .validate import validate_accuracy, map_within_tolerance

FIELDS = ["model", "variant", "p50_ms", "mean_ms", "p99_ms", "std_ms", "fps",
          "pipelined_ms_per_img", "gpu_util_pct", "gpu_mem_mb",
          "engine_load_s", "mAP_subset2000", "cuda_graph",
          "warmup", "timed", "batch", "gpu", "note"]


def _row(name, variant, stats, mp=None, note=""):
    return dict(model=name, variant=variant,
                p50_ms=round(stats["p50_ms"], 3),
                mean_ms=round(stats["mean_ms"], 3),
                p99_ms=round(stats["p99_ms"], 2),
                std_ms=round(stats["std_ms"], 3),
                fps=round(stats["fps"], 1),
                pipelined_ms_per_img=round(stats["pipelined_ms_per_img"], 3),
                gpu_util_pct=stats["gpu_util_pct"],
                gpu_mem_mb=round(stats["gpu_mem_mb"], 0),
                engine_load_s=stats["engine_load_s"],
                mAP_subset2000=("" if mp is None else round(mp, 4)),
                cuda_graph=stats["cuda_graph"], warmup=stats["warmup"],
                timed=stats["timed"], batch=stats["batch"],
                gpu="Tesla T4", note=note)


def _write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)


def run_model(name, do_map=False, do_int8=False, image=None):
    spec = C.MODELS[name]
    rows = []
    note = "" if spec["weights"] else "random-init YAML: latency only, mAP NA"

    onnx_path = export_to_onnx(name, spec)

    # ---------------- FP16 engine -------------------------------------
    eng_fp16 = build_tensorrt_engine(onnx_path, fp16=True)

    s_nograph = benchmark_engine(eng_fp16, image, use_cuda_graph=False)
    rows.append(_row(name, "trt_fp16", s_nograph, note=note))
    s_graph = benchmark_engine(eng_fp16, image, use_cuda_graph=True)

    mp = None
    if do_map and spec["weights"]:
        mp = validate_accuracy(eng_fp16, e2e=spec["e2e"])
        ref = _fp32_reference_map(name, onnx_path, spec)
        if ref is not None and not map_within_tolerance(ref, mp):
            print(f"[{name}] FP16 mAP {mp:.4f} vs FP32 {ref:.4f} exceeds "
                  f"{C.MAP_TOLERANCE} — rebuilding with per-layer FP32 fallback")
            eng_fp16 = build_tensorrt_engine(
                onnx_path, fp16=True, force_rebuild=True,
                fp32_fallback_patterns=C.FP16_FALLBACK_PATTERNS)
            mp = validate_accuracy(eng_fp16, e2e=spec["e2e"])
            s_graph = benchmark_engine(eng_fp16, image, use_cuda_graph=True)
            note = (note + "; " if note else "") + "fp32 fallback applied"
    rows.append(_row(name, "trt_fp16_graph", s_graph, mp, note))

    # ---------------- INT8 engine (optional) --------------------------
    if do_int8:
        paths = [p.strip() for p in
                 Path(C.SUBSET_LIST_TXT).read_text().splitlines() if p.strip()]
        calib = make_int8_calibrator(
            paths, C.CACHE_DIR / f"{name}_int8.calib")
        eng_int8 = build_tensorrt_engine(onnx_path, fp16=True, int8=True,
                                         calibrator=calib)
        s8 = benchmark_engine(eng_int8, image, use_cuda_graph=True)
        mp8 = validate_accuracy(eng_int8, e2e=spec["e2e"]) \
            if (do_map and spec["weights"]) else None
        rows.append(_row(name, "trt_int8_graph", s8, mp8, note))
    return rows


_FP32_MAP_CACHE: dict[str, float] = {}


def _fp32_reference_map(name, onnx_path, spec):
    """FP32-engine mAP reference for the ≤0.3 % degradation budget.
    Built once per model and cached (engine cache makes re-runs free)."""
    if name in _FP32_MAP_CACHE:
        return _FP32_MAP_CACHE[name]
    try:
        eng = build_tensorrt_engine(onnx_path, fp16=False)
        ref = validate_accuracy(eng, e2e=spec["e2e"])
        _FP32_MAP_CACHE[name] = ref
        return ref
    except Exception as ex:
        print(f"[{name}] FP32 reference mAP unavailable: {ex}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=C.MODEL_ORDER)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "trt_results.csv"))
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--image")
    args = ap.parse_args()

    all_rows = []
    for name in args.models:
        if name not in C.MODELS:
            print(f"skip unknown model: {name}")
            continue
        print(f"\n=== {name} ===")
        try:
            all_rows += run_model(name, do_map=args.map,
                                  do_int8=args.int8, image=args.image)
        except Exception as ex:
            print(f"[{name}] FAILED: {ex.__class__.__name__}: {ex}")
            all_rows.append(dict({k: "" for k in FIELDS}, model=name,
                                 variant="error",
                                 note=f"{ex.__class__.__name__}: {ex}"))
        _write_csv(args.out, all_rows)
        gc.collect()

    print(f"\nwrote {len(all_rows)} rows -> {args.out}")
    print(f"protocol: warmup={C.WARMUP_ITERS} timed={C.TIMED_ITERS} "
          f"batch={C.BATCH} imgsz={C.IMG_SIZE} nms_in_engine=True")


if __name__ == "__main__":
    main()
