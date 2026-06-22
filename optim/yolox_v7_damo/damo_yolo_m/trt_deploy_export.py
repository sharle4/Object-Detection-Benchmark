"""DAMO-YOLO-M — standalone deploy-mode TensorRT FP16 export (S3+).

Why this script exists (and why it is separate from optimize.py)
---------------------------------------------------------------
The canonical `optim/yolo/damo_yolo_m/optimize.py` TensorRT stage builds from a
PRISTINE `load_model()` whose `ZeroHead.forward_eval` still runs its in-`forward`
GFL decode + torchvision NMS and returns a `BoxList`. That data-dependent NMS
(variable box count -> dynamic shapes) is exactly the op `torch.onnx.export`
cannot trace, so the canonical TRT stage for DAMO records `status="failed"` and
never produces a latency number. This script gets one anyway, honestly, by
exporting the model in **deploy mode**.

Elementary brick being changed by "deploy mode"
-----------------------------------------------
DAMO-YOLO's `ZeroHead` gates its post-processing on a single attribute, `head.nms`
(`tools/converter.py` sets `model.head.nms = args.end2end`; a plain deploy export
passes no `--end2end`, i.e. `nms=False`). With `head.nms = False`:

  * the **in-forward torchvision NMS** (the data-dependent, non-exportable brick)
    is bypassed — no `BoxList`, no variable-length tensors;
  * `forward_eval` returns the raw `(cls_scores, bbox_preds)` tensor tuple, a
    fully **static** graph that `torch.onnx.export` traces cleanly;
  * everything upstream (TinyNASL35 backbone + GiraffeNeck + the head's conv stack
    and box decode) is unchanged, so the measured forward latency is the real
    network cost and is **cross-team comparable** with the other models' TRT
    numbers (those also time the forward, with NMS living in the adapter / outside
    `model(x)`).

TensorRT then does what it does for every model: folds Conv+BN+activation into one
tuned myelin kernel, picks per-shape FP16 Tensor-Core tactics, and collapses the
whole graph into a single engine launch (killing DAMO's ~33% per-kernel CPU launch
overhead). See `optim/yolox_v7_damo/shared/tensorrt_wrapper.py`.

Output-structure caveat (read before trusting any mAP)
------------------------------------------------------
A raw engine returns the `(cls_scores, bbox_preds)` tensors, NOT the post-NMS
`BoxList` that `damo_yolo_adapter` (imported by bench.py) consumes — and the engine
cannot reconstruct that structure. So mAP is intentionally `null` with
`mAP_status="skipped_output_format_mismatch"`, identical to how the canonical TRT
stage treats YOLOv7/DAMO. Latency timing is unaffected (it never inspects output).

Consistency with the pipeline
-----------------------------
This script reuses the FROZEN shared bricks exactly as every `optimize.py` does —
`TensorRTWrapper`, `profile_stage_ops`, `compute_speedup_factors` are imported
DIRECTLY from their modules (never via `shared/__init__.py`), the seeds / input /
preprocessing match `damo_yolo_m/bench.py`, and the per-op CSVs + multiplication
factors + deliverable-tree copies mirror the other stages. The TRT stage is a
single fused engine, so its per-op profile is the honest `TRT_fused_engine`
placeholder row (a fused engine has no per-op decomposition).

Run from the repo root (Colab T4, after the standalone `tensorrt` + `onnx` install):
    python -m optim.yolox_v7_damo.damo_yolo_m.trt_deploy_export
"""
from __future__ import annotations

import json
import random
import shutil
import traceback
from pathlib import Path

import numpy as np
import torch

# Frozen project infrastructure (loop_bench / dataset generated at runtime on Colab).
from utils.loop_bench import benchmark_inference
from models.yolo_x_v7_damo._yolo_coco_dataset import get_coco_val_subset_yolo
from models.yolo_x_v7_damo.damo_yolo_m.load import load_model
# Shared optimization bricks — imported DIRECTLY (shared/__init__.py is frozen),
# exactly like every optimize.py.
from optim.yolox_v7_damo.shared.tensorrt_wrapper import TensorRTWrapper
from optim.yolox_v7_damo.shared.stage_profiler import (
    profile_stage_ops, profile_trt_stage_ops, compute_speedup_factors)

OUT_NAME = "damo_yolo_m"
OWNER = "jesussebastian"
STAGE_NAME = "trt_deploy"  # stage_ops/<STAGE_NAME>_ops.csv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized"
STAGE_DIR = RESULTS_DIR / OUT_NAME              # per-model stage_ops/ + factors live here
STAGE_OPS_DIR = STAGE_DIR / "stage_ops"
LOAD_PY = PROJECT_ROOT / "models" / "yolo_x_v7_damo" / OUT_NAME / "load.py"

ONNX_PATH = STAGE_DIR / "damo_deploy.onnx"
ENGINE_PATH = STAGE_DIR / "engine_deploy_fp16.trt"  # distinct from any canonical engine
RESULT_JSON = STAGE_DIR / "trt_deploy_result.json"
DELIVER_DIR = PROJECT_ROOT / "outputs" / OWNER / OUT_NAME / "results"

# DAMO-YOLO preprocessing: RGB kept in [0, 255], no mean/std — matches bench.py.
PREPROC = dict(channel_order="rgb", scale=1.0)

# Fallback baseline mean latency (ms) if no baseline JSON is found (CLAUDE.md value).
HARDCODED_BASELINE_MS = 25.3

_NOTE = ("Deploy-mode export (head NMS/decode bypassed). Raw tensor output "
         "incompatible with damo_yolo_adapter. Latency valid and cross-team comparable.")


def _seed_all(seed: int = 42) -> None:
    """Protocol seeds — identical to every bench.py / optimize.py main()."""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _lat_get(lat: dict, *keys, default=None):
    """Read a latency field tolerant of naming (p50 vs p50_ms across loop_bench versions)."""
    for k in keys:
        if k in lat and lat[k] is not None:
            return lat[k]
    return default


def _set_deploy_mode(model) -> str:
    """Set DAMO-YOLO's head to deploy mode on the FRESHLY loaded model.

    The vendored ZeroHead has TWO deploy switches (confirmed attributes:
    export_with_post, nms, nms_conf_thre, nms_iou_thre) and BOTH must be OFF so
    `forward_eval` returns the raw `(cls_scores, bbox_preds)` tensors — a static,
    ONNX-exportable graph:
      * `head.nms = False`             — bypasses the in-forward torchvision NMS (the
                                         data-dependent brick that blocks export;
                                         tools/converter.py: `model.head.nms = end2end`,
                                         a plain deploy export => nms=False).
      * `head.export_with_post = False`— strips the remaining post-processing decode
                                         appended on export, leaving the bare network
                                         tensors.
    Defensive on top of those we also flip any explicit deploy/export toggle a DAMO
    fork might expose. Returns a human-readable description of exactly what was set
    (printed for Colab).
    """
    head = getattr(model, "head", None)
    if head is None:
        print("WARNING: model has no .head attribute; exporting as-is (no deploy flag set)")
        return "no_head_attribute"

    set_descr = []
    # Both ZeroHead deploy switches OFF -> raw-tensor, ONNX-exportable forward.
    for flag in ("nms", "export_with_post"):
        if hasattr(head, flag):
            setattr(head, flag, False)
            set_descr.append(f"head.{flag}=False")
    # Defensive: some DAMO-YOLO forks gate export on an explicit boolean instead.
    for flag in ("deploy", "export", "onnx_export"):
        if hasattr(head, flag):
            setattr(head, flag, True)
            set_descr.append(f"head.{flag}=True")

    if not set_descr:
        print(f"WARNING: no known deploy flag on head ({type(head).__name__}); "
              f"exporting as-is — ONNX export may fail on in-forward NMS")
        return f"no_known_flag_on_{type(head).__name__}"

    descr = ", ".join(set_descr)
    print(f"[deploy mode]     set {descr}  (head class: {type(head).__name__})")
    return descr


def _read_baseline_mean_ms() -> tuple[float, str]:
    """Baseline mean_ms for the speedup column, in the spec's fallback order:
    optimized JSON -> baseline JSON -> hardcoded CLAUDE.md value (with a warning)."""
    # 1) results/yolo/optimized/damo_yolo_m.json (optimizations[0] == baseline)
    opt_json = RESULTS_DIR / f"{OUT_NAME}.json"
    if opt_json.exists():
        try:
            data = json.loads(opt_json.read_text())
            for st in data.get("optimizations", []):
                if st.get("stage") == "baseline" and st.get("mean_ms") is not None:
                    return float(st["mean_ms"]), str(opt_json)
        except Exception:  # noqa: BLE001 — fall through to the next source
            pass
    # 2) results/yolo/damo_yolo_m_baseline.json
    base_json = PROJECT_ROOT / "results" / "yolox_v7_damo" / f"{OUT_NAME}_baseline.json"
    if base_json.exists():
        try:
            data = json.loads(base_json.read_text())
            for k in ("latency_mean_ms", "mean_ms"):
                if data.get(k) is not None:
                    return float(data[k]), str(base_json)
        except Exception:  # noqa: BLE001
            pass
    # 3) hardcoded
    print(f"WARNING: no baseline JSON found; using hardcoded baseline "
          f"mean_ms={HARDCODED_BASELINE_MS} from CLAUDE.md")
    return HARDCODED_BASELINE_MS, "hardcoded (CLAUDE.md)"


def _result_record(**fields) -> dict:
    """Assemble the trt_deploy_result.json record with the spec's exact field order."""
    rec = {
        "model": OUT_NAME,
        "stage": "trt_deploy_fp16",
        "status": fields.get("status"),
        "export_mode": "deploy_head",
        "mean_ms": fields.get("mean_ms"),
        "std_ms": fields.get("std_ms"),
        "p50_ms": fields.get("p50_ms"),
        "p95_ms": fields.get("p95_ms"),
        "p99_ms": fields.get("p99_ms"),
        "fps": fields.get("fps"),
        "engine_build_time_s": fields.get("engine_build_time_s"),
        "engine_cache_hit": fields.get("engine_cache_hit"),
        "mAP": None,
        "mAP_status": "skipped_output_format_mismatch",
        "note": _NOTE,
    }
    # Carry the extra context fields (deploy_flag_set, engine_backend, failure_reason,
    # failed_at, baseline_mean_ms, speedup) so the write-up is self-contained.
    for k, v in fields.items():
        if k not in rec:
            rec[k] = v
    return rec


def _write_json(record: dict) -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(record, indent=2))
    print(f"wrote {RESULT_JSON}")


def _write_failed_json(failed_at: str, tb: str, deploy_flag: str | None = None) -> None:
    print(f"[trt_deploy]      FAILED at {failed_at}:")
    print(tb)
    _write_json(_result_record(
        status="failed", failed_at=failed_at, failure_reason=tb,
        deploy_flag_set=deploy_flag,
        mean_ms=None, std_ms=None, p50_ms=None, p95_ms=None, p99_ms=None, fps=None,
        engine_build_time_s=None, engine_cache_hit=False,
    ))


def _compute_trt_deploy_factors() -> Path:
    """Join baseline_ops.csv + trt_deploy_ops.csv into op_speedup_factors_trt_deploy.csv.

    compute_speedup_factors always writes the FIXED name `op_speedup_factors.csv`
    (the canonical all-stages file optimize.py produces), so we run it in an isolated
    work dir then move the result — never clobbering the canonical factors. With
    stages=["baseline", "trt_deploy"] its output columns are exactly
    op_type, baseline_ms, trt_deploy_ms, trt_deploy_factor, and ops with
    baseline_ms <= 0.1 ms are already dropped (NOISE_FLOOR_MS).
    """
    baseline_csv = STAGE_OPS_DIR / "baseline_ops.csv"
    if not baseline_csv.exists():
        print(f"WARNING: {baseline_csv} not found — run "
              f"`python -m optim.yolox_v7_damo.damo_yolo_m.optimize` first to write the "
              f"baseline op breakdown; the factor table will have no baseline rows.")

    work = STAGE_DIR / "_trt_deploy_factors_work"
    work_stage_ops = work / "stage_ops"
    work_stage_ops.mkdir(parents=True, exist_ok=True)
    if baseline_csv.exists():
        shutil.copy2(baseline_csv, work_stage_ops / "baseline_ops.csv")
    shutil.copy2(STAGE_OPS_DIR / f"{STAGE_NAME}_ops.csv",
                 work_stage_ops / f"{STAGE_NAME}_ops.csv")

    tmp_csv = compute_speedup_factors(OUT_NAME, ["baseline", STAGE_NAME], work)
    final_csv = STAGE_DIR / "op_speedup_factors_trt_deploy.csv"
    shutil.move(str(tmp_csv), str(final_csv))
    shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {final_csv}")
    return final_csv


def _copy_deliverables(factors_csv: Path) -> None:
    """Mirror optimize.py: copy the factor table + trt stage_ops CSV into the zip tree."""
    (DELIVER_DIR / "stage_ops").mkdir(parents=True, exist_ok=True)
    shutil.copy2(factors_csv, DELIVER_DIR / "op_speedup_factors_trt_deploy.csv")
    shutil.copy2(STAGE_OPS_DIR / f"{STAGE_NAME}_ops.csv",
                 DELIVER_DIR / "stage_ops" / f"{STAGE_NAME}_ops.csv")
    print(f"copied deploy-mode deliverables -> {DELIVER_DIR}")


def _print_summary(baseline_mean_ms: float, baseline_src: str, result: dict) -> None:
    trt_ms = result.get("mean_ms")
    speedup = (baseline_mean_ms / trt_ms) if trt_ms else float("nan")
    print()
    print("DAMO-YOLO TRT deploy-mode results")
    print(f"Baseline mean_ms  : {baseline_mean_ms:.1f} ms   (source: {baseline_src})")
    print(f"TRT FP16 mean_ms  : {trt_ms:.1f} ms" if trt_ms else "TRT FP16 mean_ms  : n/a")
    print(f"Speedup           : {speedup:.2f}x" if trt_ms else "Speedup           : n/a")
    print(f"FPS               : {result.get('fps'):.1f}" if result.get("fps") else "FPS               : n/a")
    print("mAP               : null (skipped_output_format_mismatch)")
    print(f"Engine cache hit  : {result.get('engine_cache_hit')}")


def main() -> dict:
    # 1) seeds
    _seed_all(42)
    gpu = _gpu_name()

    # All output directories created up front.
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_OPS_DIR.mkdir(parents=True, exist_ok=True)
    DELIVER_DIR.mkdir(parents=True, exist_ok=True)

    baseline_mean_ms, baseline_src = _read_baseline_mean_ms()

    # 2) fresh canonical model (never an in-place mutated object)
    model = load_model()
    device = next(model.parameters()).device
    print(f"[load]            fresh load_model() on {device}  (gpu: {gpu})")

    # 3) deploy mode on the fresh model
    deploy_flag = _set_deploy_mode(model)

    # 4) benchmark input — index-0 image of the seed=42 2000-image COCO subset
    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640, **PREPROC)
    x = ds[0][0].unsqueeze(0).to(device)

    # 5) ONNX export (own try/except: write failed JSON + exit cleanly on failure) ----
    try:
        ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.eval()
        with torch.no_grad():
            torch.onnx.export(
                model, x, str(ONNX_PATH),
                opset_version=17,
                input_names=["images"],
                do_constant_folding=True,
                dynamo=False,  # legacy tracer — the robust path for these graphs
            )
        print(f"[onnx export]     OK -> {ONNX_PATH}")
    except Exception:  # noqa: BLE001
        _write_failed_json("onnx_export", traceback.format_exc(), deploy_flag)
        return _result_record(status="failed", failed_at="onnx_export")

    # Steps 6-9: any failure -> overwrite trt_deploy_result.json with status=failed ----
    try:
        # 6) build the TRT FP16 engine (safe to re-run: the wrapper loads a valid,
        #    load.py-fresh cache and skips the build). Built from the deploy-mode
        #    fresh model — never the optimize.py-mutated object.
        trt_model = TensorRTWrapper(
            model, x, precision="fp16",
            engine_cache_path=ENGINE_PATH, invalidate_if_newer_than=LOAD_PY,
        )
        if trt_model.engine_cache_hit:
            print(f"[trt build]       engine cache hit -> {ENGINE_PATH}")
        else:
            print(f"[trt build]       built engine [{trt_model.backend}, "
                  f"{trt_model.engine_build_time_s:.1f}s] -> {ENGINE_PATH}")

        # 7) latency — 50 warmup + 1000 timed calls, identical to every other stage
        lat = benchmark_inference(trt_model, x, n_warmup=50, n_iters=1000)
        print(f"[trt_deploy]      {lat['mean_ms']:.3f} ms  {lat['fps']:.1f} FPS")

        # 7b) per-op profiling via trt.IProfiler — decomposes the engine into real
        #     per-op rows (Conv/BN/SiLU/...) that JOIN the baseline op breakdown in
        #     _compute_trt_deploy_factors. Falls back to the single TRT_fused_engine
        #     placeholder row if tensorrt/IProfiler is unavailable.
        profile_trt_stage_ops(trt_model, x, STAGE_DIR, stage_name=STAGE_NAME,
                              total_mean_ms=lat["mean_ms"])

        # 8) per-op multiplication factors (baseline_ms / trt_deploy_ms)
        factors_csv = _compute_trt_deploy_factors()

        # 9) copy into the deliverable tree
        _copy_deliverables(factors_csv)

        # 10) result JSON (status=ok)
        speedup = (baseline_mean_ms / lat["mean_ms"]) if lat["mean_ms"] else None
        result = _result_record(
            status="ok",
            mean_ms=lat["mean_ms"], std_ms=lat["std_ms"],
            p50_ms=_lat_get(lat, "p50", "p50_ms"),
            p95_ms=_lat_get(lat, "p95", "p95_ms"),
            p99_ms=_lat_get(lat, "p99", "p99_ms"),
            fps=lat["fps"],
            engine_build_time_s=round(trt_model.engine_build_time_s, 3),
            engine_cache_hit=trt_model.engine_cache_hit,
            deploy_flag_set=deploy_flag,
            engine_backend=trt_model.backend,
            baseline_mean_ms=baseline_mean_ms,
            speedup_vs_baseline=round(speedup, 3) if speedup else None,
            device=lat.get("device"),
            n_iters=lat.get("n_iters"),
        )
        _write_json(result)
    except Exception:  # noqa: BLE001
        _write_failed_json("trt_build_or_bench", traceback.format_exc(), deploy_flag)
        return _result_record(status="failed", failed_at="trt_build_or_bench")

    # 12) summary table
    _print_summary(baseline_mean_ms, baseline_src, result)
    return result


if __name__ == "__main__":
    main()
