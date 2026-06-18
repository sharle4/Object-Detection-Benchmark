"""Single source of truth for each model's ordered optimization-stage list.

Why this file exists
--------------------
The per-op table machinery (`stage_profiler.compute_speedup_factors`,
`build_sequential_latency_table`, `build_cross_model_sequential_table`) needs the
in-order stage list for every model. Those tables can be (re)built WITHOUT a GPU —
they only join the already-written `stage_ops/<stage>_ops.csv` files — so the
no-GPU recompute entry point (`optim/yolo/recompute_op_tables.py`) and the
cross-model aggregation in `run_all_optimizations.py` both need the stage lists
WITHOUT importing torch.

Each `<model>/optimize.py` still declares its own local `STAGE_NAMES` literal (it
runs on the GPU and imports torch anyway); this module mirrors those literals so
the torch-free tooling agrees with them. `tests/test_op_tables.py` ast-parses each
optimize.py and asserts the literal here matches, so the two never drift.

This module is intentionally dependency-free (plain dict/list) so it can be loaded
standalone via importlib WITHOUT triggering the torch-importing `shared/__init__.py`
(which is frozen). Do NOT add imports here.
"""
from __future__ import annotations

# Per-model ordered stage list (stages[0] is always the FP32 baseline reference).
# MUST match the STAGE_NAMES literal in each optim/yolo/<model>/optimize.py.
MODEL_STAGE_NAMES = {
    "yolox_m":     ["baseline", "conv_bn_fusion", "amp_fp16", "cuda_graphs", "torch_compile", "tensorrt_fp16"],
    "yolox_l":     ["baseline", "conv_bn_fusion", "amp_fp16", "torch_compile", "tensorrt_fp16"],
    "yolox_x":     ["baseline", "conv_bn_fusion", "amp_fp16", "torch_compile", "tensorrt_fp16"],
    "yolov7":      ["baseline", "amp_fp16", "torch_compile", "tensorrt_fp16"],
    "yolov7x":     ["baseline", "amp_fp16", "torch_compile", "tensorrt_fp16"],
    "damo_yolo_m": ["baseline", "torch_compile", "conv_bn_fusion", "amp_fp16", "tensorrt_fp16"],
}

# Union of all stages, in canonical pipeline order. Used as the uniform column set
# of the stacked cross-model table (op_latency_sequential_ALL.csv); a model that does
# not run a given stage gets the explicit `stage_not_in_pipeline` sentinel in that
# column (yolov7/v7x have no conv_bn_fusion / cuda_graphs; only yolox_m has cuda_graphs).
CANONICAL_STAGES = ["baseline", "conv_bn_fusion", "amp_fp16", "cuda_graphs", "torch_compile", "tensorrt_fp16"]
