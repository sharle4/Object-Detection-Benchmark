"""Option C — inference-optimization orchestration (S3 + TensorRT).

Thin orchestration around the real pipelines (the optimization logic lives in
optim/yolo/*, never re-implemented here). Two subprocess steps, run in order:

  1. `python -m optim.yolo.run_all_optimizations`        — all 6 models: baseline ->
        Conv+BN fold / AMP / torch.compile / TensorRT FP16 stages + summary CSVs.
  2. `python -m optim.yolo.damo_yolo_m.trt_deploy_export` — DAMO-YOLO's deploy-mode
        TensorRT export (the canonical TRT stage fails on DAMO's BoxList head; this
        gets an honest latency number by exporting in deploy mode). Run as a SEPARATE
        step after the main pipeline.

Then it folds the human-readable optimization results into the deliverable tree
(skipping the huge TensorRT engines / ONNX intermediates) and prints the result paths.
The `tensorrt` install is left to the notebook cell (a `!pip` magic); zipping to Drive
is `run_zip.py C`.

Run from the Colab project root:
    python utils/notebooks/scripts/run_optimizations.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
OWNER = "jesussebastian"
OPTIMIZED_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized"
DELIVER_DIR = PROJECT_ROOT / "outputs" / OWNER / "_optimization_results"

_ARTIFACT_GLOBS = ("*.onnx", "*.onnx.data", "*.trt", "*.trt.ep", "*.ep",
                   "*.engine", "*.plan")


def _run(step: str, cmd: list[str]) -> int:
    print("\n" + "=" * 72)
    print(step)
    print("=" * 72)
    print(f"$ {' '.join(cmd)}  (cwd={PROJECT_ROOT})\n")
    return subprocess.run(cmd, cwd=str(PROJECT_ROOT)).returncode


def main() -> int:
    rc1 = _run("STEP 1 — optim.yolox_v7_damo.run_all_optimizations (all 6 models)",
               [sys.executable, "-m", "optim.yolox_v7_damo.run_all_optimizations"])
    if rc1 != 0:
        print(f"WARNING: run_all_optimizations exited {rc1}; continuing to the "
              f"DAMO deploy export anyway.")

    rc2 = _run("STEP 2 — optim.yolox_v7_damo.damo_yolo_m.trt_deploy_export (DAMO deploy-mode TRT)",
               [sys.executable, "-m", "optim.yolox_v7_damo.damo_yolo_m.trt_deploy_export"])
    if rc2 != 0:
        print(f"WARNING: trt_deploy_export exited {rc2} (DAMO deploy export may have "
              f"genuinely failed — see traceback above).")

    # Fold the readable optimization results into the deliverable tree (skip the huge
    # TensorRT engines / ONNX intermediates so the zip stays small).
    print("\n" + "-" * 72)
    if OPTIMIZED_DIR.exists():
        shutil.copytree(OPTIMIZED_DIR, DELIVER_DIR, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(*_ARTIFACT_GLOBS))
        print(f"copied optimization results -> {DELIVER_DIR}")
    else:
        print(f"WARNING: {OPTIMIZED_DIR} not found -- did STEP 1 succeed?")

    print("\nOptimization result paths:")
    for name in ("optimization_summary.csv", "cross_model_op_speedup.csv",
                 "optimization_log.txt"):
        p = OPTIMIZED_DIR / name
        print(f"  {'[ok]' if p.exists() else '[--]'} {p}")
    print("Done. Run `run_zip.py C` to bundle + upload to Drive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
