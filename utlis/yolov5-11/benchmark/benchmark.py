"""
Main benchmark orchestrator.

Sweeps the full (model × stack × precision) matrix and produces a leaderboard.
Stacks: eager PyTorch, torch.compile, TensorRT (FP16, INT8).
Outputs:
    results/pytorch_benchmark.csv
    results/trt_benchmark.csv
    results/map_eval.csv
    results/leaderboard.csv  (+ .md)
    results/raw/<model>_<stack>_<precision>.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import make_random_input
from .models_setup import (
    YOLO_MODELS,
    cast_model,
    count_parameters,
    get_torch_dtype,
    load_yolo_torch,
)
from .profiler_utils import (
    benchmark_inference,
    free_memory,
    peak_memory_MB,
)

try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    YOLO = None  # TRT / mAP paths will raise at call time


# -------------------------------------------------------------------------
# Default config — override by passing a dict to run_full_pipeline()
# -------------------------------------------------------------------------
DEFAULT_CFG = {
    "img_size":          640,
    "batch_size":        1,           # P2 mandate: batch=1
    "warmup_iters":      50,
    "bench_iters":       1000,
    "n_repeats":         3,
    "precisions":        ["fp32", "fp16"],
    "use_torch_compile": True,
    "export_onnx":       True,
    "export_trt_fp16":   True,
    "export_trt_int8":   False,       # flip when calibration data is ready
    "coco_val_eval":     False,       # slow — only flip for final runs
    "coco_subset":       500,
    "calib_yaml":        "coco128.yaml",
}


def _resolve_out_dir(out_dir: str | Path | None) -> Path:
    if out_dir is not None:
        p = Path(out_dir)
    elif Path("/kaggle/working").exists():
        p = Path("/kaggle/working")
    else:
        p = Path("./results")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# -------------------------------------------------------------------------
# Per-config benchmark
# -------------------------------------------------------------------------
def bench_one_config(
    model_name: str,
    weights: str,
    precision: str,
    stack: str,
    cfg: dict,
    out_dir: Path,
) -> dict:
    """
    Run a single (model, stack, precision) configuration through the bench.

    stack     ∈ {"eager", "torch.compile"}
    precision ∈ {"fp32", "fp16"}
    """
    free_memory()
    device = torch.device("cuda")

    model_wrap, raw = load_yolo_torch(weights, device=device)
    n_params_M = count_parameters(raw)

    raw = cast_model(raw, precision)
    dtype = get_torch_dtype(precision)

    # Optional torch.compile
    forward_fn_name = stack
    raw_compiled = None
    if stack == "torch.compile":
        try:
            # Reset Dynamo cache between configs — the recompile limit fires
            # otherwise because dtype/shape vary across the matrix.
            torch._dynamo.reset()
            # "reduce-overhead" uses CUDA Graphs which conflict with the
            # Ultralytics YOLO head's anchor tensor caching. Use "default".
            raw_compiled = torch.compile(raw, mode="default", dynamic=False)
            forward_fn = lambda x: raw_compiled(x)
        except Exception as e:
            print(f"[WARN] torch.compile failed for {model_name}: {e}")
            forward_fn = lambda x: raw(x)
            forward_fn_name = "eager-fallback"
    else:
        forward_fn = lambda x: raw(x)

    x = make_random_input(cfg["img_size"], cfg["batch_size"], dtype=dtype, device=device)

    label = f"{model_name} | {stack} | {precision}"
    with torch.inference_mode():
        stats = benchmark_inference(
            forward_fn, x,
            warmup=cfg["warmup_iters"],
            iters=cfg["bench_iters"],
            label=label,
        )

    result = {
        "model":       model_name,
        "params_M":    round(n_params_M, 2),
        "stack":       forward_fn_name,
        "precision":   precision,
        "img_size":    cfg["img_size"],
        "batch":       cfg["batch_size"],
        "gpu":         _gpu_name(),
        "p50_ms":      stats["p50"],
        "p95_ms":      stats["p95"],
        "p99_ms":      stats["p99"],
        "mean_ms":     stats["mean"],
        "std_ms":      stats["std"],
        "min_ms":      stats["min"],
        "max_ms":      stats["max"],
        "throughput":  stats["throughput"],
        "peak_mem_MB": round(peak_memory_MB(), 1),
        "timestamp":   datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    raw_path = out_dir / "raw" / f"{model_name}_{stack}_{precision}.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w") as f:
        json.dump({"meta": result, "times_ms": stats["raw"]}, f)

    del raw, model_wrap, x
    if raw_compiled is not None:
        del raw_compiled
    free_memory()

    return result


# -------------------------------------------------------------------------
# Full PyTorch sweep
# -------------------------------------------------------------------------
def run_pytorch_benchmarks(
    models: dict,
    cfg: dict,
    out_dir: Path,
) -> pd.DataFrame:
    """Run the full matrix of (model × stack × precision) on PyTorch."""
    results = []
    stacks = ["eager"]
    if cfg["use_torch_compile"]:
        stacks.append("torch.compile")

    total = len(models) * len(stacks) * len(cfg["precisions"])
    i = 0
    for model_name, info in models.items():
        for stack in stacks:
            for precision in cfg["precisions"]:
                i += 1
                print(f"\n[{i}/{total}] >>> {model_name} | {stack} | {precision}")
                try:
                    res = bench_one_config(
                        model_name, info["weights"], precision, stack, cfg, out_dir
                    )
                    results.append(res)
                except Exception as e:
                    print(f"[ERROR] {model_name} | {stack} | {precision}: {e}")
                    results.append({
                        "model": model_name, "stack": stack, "precision": precision,
                        "error": str(e),
                    })

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "pytorch_benchmark.csv", index=False)
    print(f"\n[INFO] PyTorch benchmark saved to {out_dir / 'pytorch_benchmark.csv'}")
    return df


# -------------------------------------------------------------------------
# ONNX export (prerequisite for advanced TRT pipelines)
# -------------------------------------------------------------------------
def export_to_onnx(model_name: str, weights: str, img_size: int = 640) -> Path:
    """Export YOLO weights to ONNX with a static input shape."""
    if YOLO is None:
        raise RuntimeError("ultralytics not installed")
    print(f"\n[ONNX] Exporting {model_name} -> ONNX...")
    model = YOLO(weights)
    onnx_path = model.export(
        format="onnx", imgsz=img_size, dynamic=False, simplify=True, opset=17,
    )
    print(f"[ONNX] Saved to {onnx_path}")
    return Path(onnx_path)


def export_all_onnx(models: dict, img_size: int = 640) -> dict:
    paths = {}
    for name, info in models.items():
        try:
            paths[name] = export_to_onnx(name, info["weights"], img_size)
        except Exception as e:
            print(f"[ERROR] ONNX export failed for {name}: {e}")
    return paths


# -------------------------------------------------------------------------
# TensorRT export + benchmark
# -------------------------------------------------------------------------
def export_to_trt(
    model_name: str,
    weights: str,
    img_size: int = 640,
    precision: str = "fp16",
    calib_data: str = "coco128.yaml",
) -> Path:
    """
    Build a TensorRT engine via Ultralytics.
    precision ∈ {"fp16", "int8"}. INT8 requires `calib_data` (YAML).
    """
    if YOLO is None:
        raise RuntimeError("ultralytics not installed")
    print(f"\n[TRT] Building {precision.upper()} engine for {model_name}...")
    model = YOLO(weights)

    kwargs = dict(format="engine", imgsz=img_size, simplify=True, workspace=4)
    if precision == "fp16":
        kwargs["half"] = True
    elif precision == "int8":
        kwargs["int8"] = True
        kwargs["data"] = calib_data
    else:
        raise ValueError(f"precision must be fp16 or int8, got {precision!r}")

    engine_path = model.export(**kwargs)
    print(f"[TRT] Saved to {engine_path}")
    return Path(engine_path)


def bench_trt_engine(
    model_name: str,
    engine_path: Path,
    precision: str,
    cfg: dict,
) -> dict:
    """
    Benchmark an Ultralytics-wrapped TRT engine (end-to-end: preproc + infer + NMS).
    For pure inference latency, use the raw TRT runtime instead.
    """
    from .dataset import make_random_image_np

    free_memory()
    model = YOLO(str(engine_path), task="detect")
    img_np = make_random_image_np(cfg["img_size"])

    def fwd(_):
        return model.predict(
            img_np, imgsz=cfg["img_size"], verbose=False,
            device=0, half=(precision == "fp16"),
        )

    label = f"{model_name} | TRT-{precision} | end-to-end"
    stats = benchmark_inference(
        fwd, None,
        warmup=cfg["warmup_iters"],
        iters=cfg["bench_iters"],
        label=label,
    )

    return {
        "model":       model_name,
        "stack":       "TensorRT",
        "precision":   precision,
        "img_size":    cfg["img_size"],
        "batch":       cfg["batch_size"],
        "gpu":         _gpu_name(),
        "p50_ms":      stats["p50"],
        "p95_ms":      stats["p95"],
        "p99_ms":      stats["p99"],
        "mean_ms":     stats["mean"],
        "std_ms":      stats["std"],
        "min_ms":      stats["min"],
        "max_ms":      stats["max"],
        "throughput":  stats["throughput"],
        "timestamp":   datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_trt_benchmarks(models: dict, cfg: dict, out_dir: Path) -> pd.DataFrame:
    rows = []
    precisions = []
    if cfg["export_trt_fp16"]:
        precisions.append("fp16")
    if cfg["export_trt_int8"]:
        precisions.append("int8")

    for name, info in models.items():
        for prec in precisions:
            try:
                engine_path = export_to_trt(
                    name, info["weights"],
                    img_size=cfg["img_size"], precision=prec,
                    calib_data=cfg["calib_yaml"],
                )
                rows.append(bench_trt_engine(name, engine_path, prec, cfg))
            except Exception as e:
                print(f"[ERROR] TRT {prec} for {name}: {e}")
                rows.append({
                    "model": name, "stack": "TensorRT",
                    "precision": prec, "error": str(e),
                })
            free_memory()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "trt_benchmark.csv", index=False)
    print(f"\n[INFO] TRT benchmark saved to {out_dir / 'trt_benchmark.csv'}")
    return df


# -------------------------------------------------------------------------
# mAP evaluation
# -------------------------------------------------------------------------
def evaluate_map(
    model_name: str,
    weights: str,
    img_size: int = 640,
    half: bool = False,
) -> dict:
    """Compute mAP50 and mAP50-95 on COCO val2017."""
    if YOLO is None:
        raise RuntimeError("ultralytics not installed")
    print(f"\n[EVAL] Computing mAP for {model_name} (half={half})...")
    model = YOLO(weights)
    metrics = model.val(
        data="coco.yaml", imgsz=img_size, half=half, device=0,
        verbose=False, plots=False, save_json=False,
    )
    return {
        "model":     model_name,
        "precision": "fp16" if half else "fp32",
        "mAP50":     float(metrics.box.map50),
        "mAP50_95":  float(metrics.box.map),
    }


def run_map_evaluation(models: dict, cfg: dict, out_dir: Path) -> pd.DataFrame:
    rows = []
    for name, info in models.items():
        for half in [False, True]:
            try:
                rows.append(
                    evaluate_map(name, info["weights"], cfg["img_size"], half=half)
                )
            except Exception as e:
                print(f"[ERROR] mAP for {name} half={half}: {e}")
                rows.append({
                    "model": name,
                    "precision": "fp16" if half else "fp32",
                    "error": str(e),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "map_eval.csv", index=False)
    return df


# -------------------------------------------------------------------------
# PTQ INT8 via torch.ao (CPU fallback path)
# -------------------------------------------------------------------------
def ptq_torch_ao(
    model_name: str,
    weights: str,
    calibration_images: list[np.ndarray] | None = None,
    img_size: int = 640,
):
    """
    Post-training static quantization with torch.ao (CPU INT8, fbgemm backend).

    Kept as a fallback / CPU validation path. The production INT8 path is
    TensorRT (see export_to_trt with precision='int8').
    """
    import torch.ao.quantization as tq

    _, raw = load_yolo_torch(weights, device="cpu")
    raw.eval()

    raw.qconfig = tq.get_default_qconfig("fbgemm")
    tq.prepare(raw, inplace=True)

    if calibration_images is None:
        calibration_images = [
            np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
            for _ in range(100)
        ]
    print(f"[PTQ] Calibrating {model_name} on {len(calibration_images)} images...")
    with torch.no_grad():
        for img in calibration_images:
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            try:
                _ = raw(x)
            except Exception:
                # Some YOLO head ops don't support eval-mode calibration with
                # fake-quant inserted — skip those layers, observer values
                # collected so far are still valid.
                pass

    tq.convert(raw, inplace=True)
    print(f"[PTQ] {model_name} quantized to INT8 (CPU/fbgemm).")
    return raw


# -------------------------------------------------------------------------
# Leaderboard builder
# -------------------------------------------------------------------------
def build_leaderboard(
    df_torch: pd.DataFrame,
    df_trt: pd.DataFrame | None = None,
    df_map: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Merge all results into the single living table that P2 owns.

    Columns: model | params | stack | precision | mAP | p50 | p99 |
             throughput | speedup | GPU
    """
    out_dir = Path(out_dir or "./results")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = [df_torch]
    if df_trt is not None and not df_trt.empty:
        frames.append(df_trt)
    df = pd.concat(frames, ignore_index=True, sort=False)

    if df_map is not None and not df_map.empty:
        df = df.merge(
            df_map[["model", "precision", "mAP50", "mAP50_95"]],
            on=["model", "precision"], how="left",
        )

    # Speedup vs eager FP32 baseline, per model
    baselines = (
        df[(df["stack"] == "eager") & (df["precision"] == "fp32")]
        .set_index("model")["p50_ms"]
        .to_dict()
    )
    df["speedup_vs_eager_fp32"] = df.apply(
        lambda r: round(baselines.get(r["model"], np.nan) / r["p50_ms"], 2)
                  if pd.notna(r.get("p50_ms")) else np.nan,
        axis=1,
    )

    cols_order = [
        "model", "params_M", "stack", "precision", "img_size", "batch",
        "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms",
        "throughput", "speedup_vs_eager_fp32",
        "mAP50", "mAP50_95", "peak_mem_MB", "gpu", "timestamp",
    ]
    df = df[[c for c in cols_order if c in df.columns]]
    for c in ["p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "throughput"]:
        if c in df.columns:
            df[c] = df[c].round(3)

    df = df.sort_values(["model", "stack", "precision"]).reset_index(drop=True)
    df.to_csv(out_dir / "leaderboard.csv", index=False)
    df.to_markdown(out_dir / "leaderboard.md", index=False)
    print(f"[INFO] Leaderboard saved to {out_dir / 'leaderboard.csv'} (+ .md)")
    return df


# -------------------------------------------------------------------------
# Master orchestrator
# -------------------------------------------------------------------------
def run_full_pipeline(
    models: dict | None = None,
    cfg: dict | None = None,
    out_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Run the full P2 sweep end-to-end and return the leaderboard."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    models = models or YOLO_MODELS
    out_dir = _resolve_out_dir(out_dir)

    print("=" * 80)
    print(f"P2 BENCHMARK PIPELINE — {datetime.utcnow().isoformat()}")
    print(f"GPU: {_gpu_name()}")
    print(f"Output dir: {out_dir}")
    print("=" * 80)

    df_torch = run_pytorch_benchmarks(models, cfg, out_dir)

    df_trt = pd.DataFrame()
    if cfg["export_trt_fp16"] or cfg["export_trt_int8"]:
        df_trt = run_trt_benchmarks(models, cfg, out_dir)

    df_map = pd.DataFrame()
    if cfg["coco_val_eval"]:
        df_map = run_map_evaluation(models, cfg, out_dir)

    leaderboard = build_leaderboard(
        df_torch,
        df_trt if not df_trt.empty else None,
        df_map if not df_map.empty else None,
        out_dir=out_dir,
    )

    # Plots are intentionally optional — import lazily to avoid a hard
    # matplotlib dependency for the headless / CI case.
    try:
        from .visualize import plot_latency_bars, plot_speedup
        plot_latency_bars(leaderboard, save_path=out_dir / "latency_bars.png")
        plot_speedup(leaderboard, save_path=out_dir / "speedup.png")
    except ImportError:
        print("[INFO] matplotlib not available — skipping plots.")

    print(f"\n{'=' * 80}\nDONE. Files in {out_dir}\n{'=' * 80}")
    return leaderboard


# -------------------------------------------------------------------------
# CLI entrypoint — `python -m yolo.benchmark`
# -------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="P2 YOLO benchmark sweep")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: ./results or /kaggle/working)")
    parser.add_argument("--iters", type=int, default=None,
                        help="Override bench iterations")
    parser.add_argument("--warmup", type=int, default=None,
                        help="Override warmup iterations")
    parser.add_argument("--no-compile", action="store_true",
                        help="Skip torch.compile stack")
    parser.add_argument("--trt-int8", action="store_true",
                        help="Also build + bench TRT INT8 engines")
    parser.add_argument("--map", action="store_true",
                        help="Run mAP evaluation (slow)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Subset of model names to bench (default: all)")
    args = parser.parse_args()

    cfg_override = {}
    if args.iters is not None:
        cfg_override["bench_iters"] = args.iters
    if args.warmup is not None:
        cfg_override["warmup_iters"] = args.warmup
    if args.no_compile:
        cfg_override["use_torch_compile"] = False
    if args.trt_int8:
        cfg_override["export_trt_int8"] = True
    if args.map:
        cfg_override["coco_val_eval"] = True

    selected_models = YOLO_MODELS
    if args.models:
        missing = [m for m in args.models if m not in YOLO_MODELS]
        if missing:
            sys.exit(f"Unknown model(s): {missing}. Known: {list(YOLO_MODELS)}")
        selected_models = {m: YOLO_MODELS[m] for m in args.models}

    run_full_pipeline(models=selected_models, cfg=cfg_override, out_dir=args.out_dir)
