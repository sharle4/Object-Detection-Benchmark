"""Run all 5 DETR-family baselines sequentially and aggregate JSONs to a CSV.

Each model is run via _bench_common.run_bench, which writes results/distill/<name>.json
on success and logs the traceback on failure (continuing with the next model).
After all five attempts, this script reads the JSON for each model that
succeeded in this run and writes results/distill/baseline_detr_family.csv
with the required columns (stale JSONs from prior runs are ignored).

The (model_name, load_model) list below is the canonical row order in the CSV.
"""
from __future__ import annotations
import csv
import gc
import json

import torch

from models.detr._bench_common import RESULTS_DIR, _log, _now_iso, run_bench
from models.detr.detr_r50.load import load_model as load_detr_r50
from models.detr.deformable_detr_r50.load import load_model as load_deformable_detr_r50
from models.detr.conditional_detr_r50.load import load_model as load_conditional_detr_r50
from models.detr.dab_detr_r50.load import load_model as load_dab_detr_r50
from models.detr.dn_detr_r50.load import load_model as load_dn_detr_r50

MODELS = [
    ("detr_r50",             load_detr_r50),
    ("deformable_detr_r50",  load_deformable_detr_r50),
    ("conditional_detr_r50", load_conditional_detr_r50),
    ("dab_detr_r50",         load_dab_detr_r50),
    ("dn_detr_r50",          load_dn_detr_r50),
]

CSV_PATH = RESULTS_DIR / "baseline_detr_family.csv"
CSV_COLUMNS = ["model", "params_M", "mAP", "latency_mean_ms", "latency_std_ms", "latency_p95_ms", "fps"]


def main() -> None:
    succeeded: list[str] = []
    failed: list[str] = []
    for name, loader in MODELS:
        result = run_bench(name, loader)
        if result is None:
            failed.append(name)
        else:
            succeeded.append(name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []
    for name, _ in MODELS:
        if name not in succeeded:
            continue
        json_path = RESULTS_DIR / f"{name}.json"
        data = json.loads(json_path.read_text(encoding="utf-8"))
        rows.append({k: data[k] for k in CSV_COLUMNS})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    _log(f"=== {_now_iso()}  run_all_baselines summary ===")
    _log(f"succeeded ({len(succeeded)}): {', '.join(succeeded) or '(none)'}")
    _log(f"failed    ({len(failed)}): {', '.join(failed) or '(none)'}")
    _log(f"wrote {CSV_PATH} ({len(rows)} row(s))")


if __name__ == "__main__":
    main()
