"""Rebuild the per-op tables from EXISTING stage_ops CSVs — NO GPU, NO torch.

What this is for
----------------
The latency benchmark and the per-stage `torch.profiler` pass (which WRITES the raw
`results/yolo/optimized/<model>/stage_ops/<stage>_ops.csv` files) need a GPU and run on
Colab. But the *joining* of those CSVs into the comparison tables is pure CSV
arithmetic. This script re-runs ONLY that join:

    python -m optim.yolo.recompute_op_tables

For every model it regenerates, from whatever stage_ops CSVs are already present:
  * op_speedup_factors.csv        (FIX A/B/C/D: Conv_total headline + explicit sentinels)
  * op_speedup_factors_meta.csv   (per-stage profiling granularity)
  * op_latency_sequential.csv     (Phase 2: vs-baseline AND vs-previous-stage factors)
and copies each into outputs/jesussebastian/<model>/results/. Then it stacks all six
into results/yolo/optimized/op_latency_sequential_ALL.csv and copies that into
outputs/jesussebastian/_optimization_results/.

It does NOT re-profile and NEVER touches a latency number — so it is safe to run on a
machine with no GPU/torch to refresh the tables after a stage_profiler.py logic change.
If a model has no stage_ops CSVs yet (e.g. before the first Colab run), its cells come
out as the explicit `stage_not_run` sentinel — honest, never fabricated.

Why importlib instead of `from optim.yolo.shared.stage_profiler import ...`
---------------------------------------------------------------------------
That package import would execute the FROZEN `optim/yolo/shared/__init__.py`, which
imports the torch-dependent wrappers (conv_bn_fusion / amp_wrapper / cuda_graph_wrapper)
and would crash on a torch-less box. `stage_profiler.py` and `stage_names.py` have no
module-level package imports (torch is lazy in stage_profiler), so we load them directly
by file path, bypassing the package __init__ entirely.
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # optim/yolo
_SHARED = _HERE / "shared"
PROJECT_ROOT = _HERE.parents[1]                  # repo root
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized"
OWNER = "jesussebastian"

_PER_MODEL_FILES = ("op_speedup_factors.csv", "op_speedup_factors_meta.csv",
                    "op_latency_sequential.csv")


def _load_standalone(mod_name, path):
    """Import a single .py file WITHOUT running its package __init__ (torch-free)."""
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sp = _load_standalone("_stage_profiler_standalone", _SHARED / "stage_profiler.py")
names = _load_standalone("_stage_names_standalone", _SHARED / "stage_names.py")


def recompute_model(model, stages):
    """Rebuild one model's op_speedup_factors / meta / sequential CSVs + deliver-copy."""
    stage_dir = RESULTS_DIR / model
    sp.compute_speedup_factors(model, stages, stage_dir)        # + meta CSV
    sp.build_sequential_latency_table(model, stages, stage_dir)
    deliver = PROJECT_ROOT / "outputs" / OWNER / model / "results"
    deliver.mkdir(parents=True, exist_ok=True)
    for fname in _PER_MODEL_FILES:
        src = stage_dir / fname
        if src.exists():
            shutil.copy2(src, deliver / fname)


def build_cross_model(model_stage_names=None, results_dir=None, deliver=True):
    """Stack every model into op_latency_sequential_ALL.csv (+ deliver-copy)."""
    model_stage_names = model_stage_names or names.MODEL_STAGE_NAMES
    results_dir = Path(results_dir) if results_dir else RESULTS_DIR
    out = results_dir / "op_latency_sequential_ALL.csv"
    sp.build_cross_model_sequential_table(
        model_stage_names, results_dir, out, names.CANONICAL_STAGES)
    if deliver:
        dst = PROJECT_ROOT / "outputs" / OWNER / "_optimization_results"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, dst / "op_latency_sequential_ALL.csv")
    return out


def recompute_all():
    for model, stages in names.MODEL_STAGE_NAMES.items():
        recompute_model(model, stages)
    return build_cross_model()


def main():
    print("Recomputing per-op tables from EXISTING stage_ops CSVs (no GPU / no torch)...")
    recompute_all()
    print("done. (cells read 'stage_not_run' for any model whose stage_ops CSVs are "
          "not present yet — re-run on Colab after run_all_optimizations to fill them)")


if __name__ == "__main__":
    main()
