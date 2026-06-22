"""Option B / step 1 — run all six FP32 baseline benches.

Thin orchestration around `python -m models.yolo_x_v7_damo.run_all_baselines` (the real model
code lives there; this script never re-implements it). It streams the subprocess
output and prints where the results landed. Extracted from notebook 05's `optB`
mega-cell so the notebook stays small and Claude Code only reads this file when the
baseline run is what matters.

Run from the Colab project root:
    python utils/notebooks/scripts/run_baselines.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _project_root() -> Path:
    """Locate the repo root from any CWD: $PROJECT_ROOT, the Colab clone, or the
    three-levels-up parent of this file (utils/notebooks/scripts/<this>.py)."""
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"


def main() -> int:
    print("=" * 72)
    print("RUN BASELINES — models.yolo_x_v7_damo.run_all_baselines (all 6 models, ~30-45 min)")
    print("=" * 72)
    cmd = [sys.executable, "-m", "models.yolo_x_v7_damo.run_all_baselines"]
    print(f"$ {' '.join(cmd)}  (cwd={PROJECT_ROOT})\n")
    # No capture: stream live so Colab shows per-model progress as it happens.
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))

    print("\n" + "-" * 72)
    if proc.returncode != 0:
        print(f"run_all_baselines FAILED (exit {proc.returncode}) — see output above.")
        return proc.returncode

    print("Baseline results:")
    for name in ("baseline_yolo_family.csv", "baseline_log.txt"):
        p = RESULTS_DIR / name
        print(f"  {'[ok]' if p.exists() else '[--]'} {p}")
    jsons = sorted(RESULTS_DIR.glob("*.json"))
    print(f"  per-model JSONs: {len(jsons)} in {RESULTS_DIR}")
    for j in jsons:
        print(f"    {j.name}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
