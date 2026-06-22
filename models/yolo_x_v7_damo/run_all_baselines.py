"""Run all six YOLO-family bench scripts sequentially, aggregate to CSV.

Each bench is launched as a subprocess so a crash in one model does not abort
the others. Per-model JSONs are written by the individual bench.py scripts into
`results/yolox_v7_damo/`; this aggregator reads them back and emits:

    results/yolox_v7_damo/baseline_yolo_family.csv  -- one row per successful model
    results/yolox_v7_damo/baseline_log.txt          -- combined stdout/stderr per model

Invoke from repo root:

    python -m models.yolo_x_v7_damo.run_all_baselines
"""
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
CSV_PATH = RESULTS_DIR / "baseline_yolo_family.csv"
LOG_PATH = RESULTS_DIR / "baseline_log.txt"

MODELS = [
    "yolox_m",
    "yolox_l",
    "yolox_x",
    "yolov7",
    "yolov7x",
    "damo_yolo_m",
]

CSV_COLUMNS = [
    "model", "params_M",
    "mAP", "mAP_50", "mAP_75", "mAP_small", "mAP_medium", "mAP_large", "n_predictions",
    "latency_mean_ms", "latency_std_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "fps", "n_iters", "device",
]


def _run_one(model: str, log_file) -> bool:
    cmd = [sys.executable, "-m", f"models.yolo_x_v7_damo.{model}.bench"]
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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w") as log_file:
        log_file.write(f"run_all_baselines start: {datetime.now().isoformat(timespec='seconds')}\n")
        results: list[dict] = []
        for m in MODELS:
            ok = _run_one(m, log_file)
            if not ok:
                continue
            json_path = RESULTS_DIR / f"{m}.json"
            if not json_path.exists():
                log_file.write(f"WARN: {m} reported success but {json_path} not written\n")
                continue
            try:
                results.append(json.loads(json_path.read_text()))
            except Exception as e:  # noqa: BLE001
                log_file.write(f"WARN: failed to parse {json_path}: {e}\n")

        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r in results:
                writer.writerow(r)

    print(f"\nwrote {CSV_PATH}  ({len(results)}/{len(MODELS)} models)")
    print(f"wrote {LOG_PATH}")


if __name__ == "__main__":
    main()
