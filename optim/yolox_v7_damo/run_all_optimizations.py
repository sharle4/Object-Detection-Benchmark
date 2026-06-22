"""Run all six YOLO-family optimize.py scripts sequentially, aggregate to CSV.

Mirrors models/yolo/run_all_baselines.py: each optimize.py is launched as a
subprocess so a crash in one model does not abort the others. Per-model JSONs are
written by the individual optimize.py scripts into results/yolo/optimized/; this
aggregator reads them back and emits:

    results/yolo/optimized/optimization_summary.csv  -- one row per (model, stage)
    results/yolo/optimized/optimization_log.txt      -- combined stdout/stderr

`speedup_vs_baseline = baseline_mean_ms / stage_mean_ms`, where the baseline
mean latencies are the FP32 numbers measured in the S3 baseline run (hardcoded
below — the baseline result JSONs are gitignored runtime artifacts, so we cannot
read them from the repo).

Invoke from repo root (Colab):

    python -m optim.yolo.run_all_optimizations
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized"
CSV_PATH = RESULTS_DIR / "optimization_summary.csv"
LOG_PATH = RESULTS_DIR / "optimization_log.txt"
CROSS_OP_CSV = RESULTS_DIR / "cross_model_op_speedup.csv"
# TRT per-op factors now come from a REAL trt.IProfiler per-layer pass (see
# optim/yolo/shared/stage_profiler.profile_trt_stage_ops), so avg_factor_trt below
# carries genuine multiplication factors. TRT_OP_NOTE is only the FALLBACK shown for an
# op where no model produced a TRT factor (e.g. the engine fell back to the single-
# fused-engine placeholder because tensorrt / trt.IProfiler was unavailable).
TRT_OP_NOTE = "TRT: single fused engine"

MODELS = [
    "yolox_m",
    "yolox_l",
    "yolox_x",
    "yolov7",
    "yolov7x",
    "damo_yolo_m",
]

# FP32 baseline mean latency (ms) per model, T4 / batch=1, from the S3 baseline
# run. Used only to compute speedup_vs_baseline (the baseline result files are
# runtime-generated and gitignored, so they are not readable from a fresh clone).
BASELINE_MEAN_MS = {
    "yolox_m": 21.8,
    "yolox_l": 41.8,
    "yolox_x": 75.6,
    "yolov7": 33.9,
    "yolov7x": 60.7,
    "damo_yolo_m": 25.3,
}

CSV_COLUMNS = [
    "model", "stage", "opt_applied", "elementary_op_changed",
    "mean_ms", "fps", "mAP", "speedup_vs_baseline", "status",
]


def _run_one(model: str, log_file) -> bool:
    """Launch one model's optimize.py as a subprocess; return success."""
    cmd = [sys.executable, "-m", f"optim.yolox_v7_damo.{model}.optimize"]
    header = f"\n===== {datetime.now().isoformat(timespec='seconds')}  {' '.join(cmd)} =====\n"
    print(header.strip())
    log_file.write(header)
    log_file.flush()
    try:
        proc = subprocess.run(
            cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
        )
    except Exception as e:  # noqa: BLE001
        log_file.write(f"FAILED TO LAUNCH: {e}\n")
        return False
    log_file.write(proc.stdout)
    if proc.stderr:
        log_file.write("--- stderr ---\n")
        log_file.write(proc.stderr)
    log_file.write(f"--- exit_code={proc.returncode} ---\n")
    log_file.flush()
    if proc.returncode != 0:
        print(f"  FAILED  {model}  (exit {proc.returncode}; see {LOG_PATH})")
        return False
    print(f"  OK      {model}")
    return True


def _rows_for_model(model: str, payload: dict) -> list[dict]:
    """Flatten one model's JSON into CSV rows, one per optimization stage."""
    base_ms = BASELINE_MEAN_MS.get(model)
    rows = []
    for stage in payload.get("optimizations", []):
        mean_ms = stage.get("mean_ms")
        speedup = (base_ms / mean_ms) if (base_ms and mean_ms) else ""
        rows.append({
            "model": model,
            "stage": stage.get("stage"),
            "opt_applied": stage.get("opt_applied"),
            "elementary_op_changed": stage.get("elementary_op_changed"),
            "mean_ms": mean_ms,
            "fps": stage.get("fps"),
            "mAP": stage.get("mAP"),
            "speedup_vs_baseline": round(speedup, 3) if isinstance(speedup, float) else speedup,
            # "status" is only set by the tensorrt_fp16 stage (ok/failed); blank for
            # the legacy fusion/AMP/graph/compile stages, which never report one.
            "status": stage.get("status", ""),
        })
    return rows


def _stage_ms(payload: dict, stage_name: str):
    """mean_ms of the first stage with the given name, or None."""
    for st in payload.get("optimizations", []):
        if st.get("stage") == stage_name:
            return st.get("mean_ms")
    return None


def _native_final_ms(payload: dict):
    """mean_ms of the last optimized stage that is neither baseline nor TensorRT —
    i.e. the PyTorch-native 'final' model. With the torch.compile stage now applied
    to every model, this is normally the torch_compile row (it runs last before
    TensorRT); it falls through to AMP / CUDA-graphs if compile was a no-op."""
    prev = [st for st in payload.get("optimizations", [])
            if st.get("stage") not in ("baseline", "tensorrt_fp16")]
    return prev[-1].get("mean_ms") if prev else None


def _trt_status(payload: dict) -> str:
    for st in payload.get("optimizations", []):
        if st.get("stage") == "tensorrt_fp16":
            return st.get("status", "?")
    return "absent"


def _print_summary(payloads: dict) -> None:
    """Print a baseline -> AMP-final -> TensorRT-FP16 latency comparison table."""
    def f(v):
        return f"{v:7.2f}" if isinstance(v, (int, float)) else f"{'--':>7}"

    def sp(base, other):
        if isinstance(base, (int, float)) and isinstance(other, (int, float)) and other:
            return f"{base / other:5.2f}x"
        return "   -- "

    print("\n" + "=" * 88)
    print("S3 + TensorRT latency summary  (T4, batch=1, mean ms)")
    print("=" * 88)
    print(f"{'model':<13}{'base':>9}{'native_fin':>11}{'trt_fp16':>10}   "
          f"{'nat_sp':>6} {'trt_sp':>6}   trt_status")
    print("-" * 88)
    for m, p in payloads.items():
        base, nat, trt = _stage_ms(p, "baseline"), _native_final_ms(p), _stage_ms(p, "tensorrt_fp16")
        print(f"{m:<13}{f(base):>9}{f(nat):>11}{f(trt):>10}   "
              f"{sp(base, nat):>6} {sp(base, trt):>6}   {_trt_status(p)}")
    print("=" * 88)
    print("native_fin = best PyTorch-native stage (normally torch.compile)")
    print("nat_sp = baseline/native_fin ; trt_sp = baseline/trt_fp16  (higher = faster)")


def _read_op_factors(model: str, factor_col: str) -> dict:
    """Return {op_type: factor} from a model's op_speedup_factors.csv for one stage's
    factor column (e.g. 'amp_fp16_factor'). Missing file/column/blank cells -> skipped.
    Only real per-op rows carry a numeric factor; the TRT / fused-graph placeholder
    rows have unique op_types and no factor, so they are naturally excluded here."""
    path = RESULTS_DIR / model / "op_speedup_factors.csv"
    out = {}
    if not path.exists():
        return out
    try:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    out[row["op_type"]] = float(row.get(factor_col, ""))
                except (TypeError, ValueError):
                    continue
    except Exception:  # noqa: BLE001 — a malformed CSV must not abort the aggregate
        return {}
    return out


def _cross_model_op_speedup(models) -> None:
    """Average each op type's AMP, torch.compile and TensorRT multiplication factor
    across all models that produced an op_speedup_factors.csv, write
    cross_model_op_speedup.csv, and print a compact table. avg_factor_amp is the
    meaningful AMP column (AMP runs eager so torch.profiler decomposes it per op);
    torch.compile usually collapses to a single fused graph (placeholder, no per-op
    rows) so avg_factor_compile is often blank. avg_factor_trt now carries REAL per-op
    factors recovered by profile_trt_stage_ops' trt.IProfiler pass (tagged
    trt_profiler="IProfiler"); it falls back to TRT_OP_NOTE only for an op where no
    model produced a TRT factor."""
    from collections import defaultdict
    amp, comp, trt = defaultdict(list), defaultdict(list), defaultdict(list)
    for m in models:
        for op, fac in _read_op_factors(m, "amp_fp16_factor").items():
            amp[op].append(fac)
        for op, fac in _read_op_factors(m, "torch_compile_factor").items():
            comp[op].append(fac)
        # TRT factors are now REAL per-op rows (trt.IProfiler decomposes the engine), so
        # the tensorrt_fp16_factor column joins like any other stage. Only models whose
        # engine actually built AND decomposed contribute; a placeholder/failed TRT
        # stage carries a unique op_type and never lands a numeric factor here.
        for op, fac in _read_op_factors(m, "tensorrt_fp16_factor").items():
            trt[op].append(fac)

    ops = sorted(set(amp) | set(comp) | set(trt))
    if not ops:
        print("cross_model_op_speedup: no per-model op_speedup_factors.csv found; skipped")
        return

    cols = ["op_type", "avg_factor_amp", "avg_factor_compile", "avg_factor_trt",
            "n_models_amp", "n_models_compile", "n_models_trt", "trt_profiler"]
    rows = []
    for op in ops:
        a, c, t = amp.get(op, []), comp.get(op, []), trt.get(op, [])
        rows.append({
            "op_type": op,
            "avg_factor_amp":     round(sum(a) / len(a), 3) if a else "",
            "avg_factor_compile": round(sum(c) / len(c), 3) if c else "",
            "avg_factor_trt":     round(sum(t) / len(t), 3) if t else TRT_OP_NOTE,
            "n_models_amp":       len(a),
            "n_models_compile":   len(c),
            "n_models_trt":       len(t),
            # Tag the TRT factor source so a future torch.profiler-based TRT row stays
            # distinguishable from these trt.IProfiler-derived ones.
            "trt_profiler":       "IProfiler",
        })
    with open(CROSS_OP_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {CROSS_OP_CSV}  ({len(rows)} op types)")

    print("\n" + "=" * 72)
    print("Cross-model per-op multiplication factor  (avg over models; >1 = faster)")
    print("=" * 72)
    print(f"{'op_type':<20}{'amp':>8}{'compile':>9}{'trt':>8}   trt_src")
    print("-" * 72)
    for r in rows:
        a = f"{r['avg_factor_amp']:>8}" if r["avg_factor_amp"] != "" else f"{'--':>8}"
        c = f"{r['avg_factor_compile']:>9}" if r["avg_factor_compile"] != "" else f"{'--':>9}"
        t = (f"{r['avg_factor_trt']:>8}" if isinstance(r["avg_factor_trt"], (int, float))
             else f"{'--':>8}")
        print(f"{r['op_type']:<20}{a}{c}{t}   {r['trt_profiler']}")
    print("=" * 72)
    print("avg_factor_amp/_trt = mean over models of baseline_ms/<stage>_ms per op")
    print("trt factors come from a real trt.IProfiler per-layer pass "
          "(trt_profiler=IProfiler); '--' = no model produced a TRT op factor for it")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w") as log_file:
        log_file.write(f"run_all_optimizations start: {datetime.now().isoformat(timespec='seconds')}\n")
        all_rows: list[dict] = []
        payloads: dict[str, dict] = {}
        for m in MODELS:
            ok = _run_one(m, log_file)
            if not ok:
                continue
            json_path = RESULTS_DIR / f"{m}.json"
            if not json_path.exists():
                log_file.write(f"WARN: {m} reported success but {json_path} not written\n")
                continue
            try:
                payload = json.loads(json_path.read_text())
            except Exception as e:  # noqa: BLE001
                log_file.write(f"WARN: failed to parse {json_path}: {e}\n")
                continue
            all_rows.extend(_rows_for_model(m, payload))
            payloads[m] = payload

        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\nwrote {CSV_PATH}  ({len(all_rows)} rows)")
    print(f"wrote {LOG_PATH}")
    _print_summary(payloads)
    # Cross-model per-op multiplication factors, read back from each model's
    # op_speedup_factors.csv (written by compute_speedup_factors in each optimize.py).
    _cross_model_op_speedup(MODELS)
    # Stacked sequential per-op latency table across all six models (Phase 2:
    # op_latency_sequential_ALL.csv). Built from the same stage_ops CSVs via the
    # torch-free recompute helper, so it never re-profiles and never aborts the run.
    try:
        from optim.yolox_v7_damo.recompute_op_tables import build_cross_model
        build_cross_model()
    except Exception as e:  # noqa: BLE001 — table aggregation must not fail the run
        print(f"cross-model sequential table skipped: {e!r}")


if __name__ == "__main__":
    main()
