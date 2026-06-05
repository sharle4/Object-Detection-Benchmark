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
RESULTS_DIR = PROJECT_ROOT / "results" / "yolo" / "optimized"
CSV_PATH = RESULTS_DIR / "optimization_summary.csv"
LOG_PATH = RESULTS_DIR / "optimization_log.txt"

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
    "mean_ms", "fps", "mAP", "speedup_vs_baseline",
]


def _run_one(model: str, log_file) -> bool:
    """Launch one model's optimize.py as a subprocess; return success."""
    cmd = [sys.executable, "-m", f"optim.yolo.{model}.optimize"]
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
        })
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w") as log_file:
        log_file.write(f"run_all_optimizations start: {datetime.now().isoformat(timespec='seconds')}\n")
        all_rows: list[dict] = []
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

        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\nwrote {CSV_PATH}  ({len(all_rows)} rows)")
    print(f"wrote {LOG_PATH}")


if __name__ == "__main__":
    main()
