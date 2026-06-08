"""Per-op-type acceleration-delta harness for the DETR family.

Runs the per-op-type profiler (torch.profiler, leaf modules tagged with
record_function("optype::ClassName")) under each optimization config and
reports the device-time delta PER OP-TYPE vs the fp32 baseline:

  - which ops a technique actually speeds up (Conv2d under +amp),
  - which it removes (FrozenBatchNorm2d under +convbn -> "folded"),
  - device time it can't attribute to a tagged op-type -> a single
    `fused/other` row (this is how torch.compile / CUDA graphs will surface
    once they land; for the eager convbn/amp configs the residual is small).

Artifacts (gitignored, results/optim/):
  - detr_acceleration_op_deltas.csv  (one row per model x config x op_type)
  - detr_acceleration_op_leaderboard.md  (op-types ranked by speedup)

Pure helpers (aggregate_optypes / diff_ops / rank_leaderboard / write_op_csv)
are torch-free and unit-tested locally. torch + torch.profiler are imported
lazily inside the profiler path, which is Colab-verified.

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.profile_ops
    python -m optim.detr_acceleration.profile_ops detr_r50 deformable_detr_r50
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

OPTYPE_PREFIX = "optype::"
FUSED_LABEL = "fused/other"


def aggregate_optypes(
    records: List[Tuple[str, float]], total_device_ms: float
) -> Dict[str, float]:
    """Sum tagged leaf-region device times per op-type, plus a residual.

    `records` is [(label, inclusive_device_ms)] from the profiler. Only labels
    starting with "optype::" count; their class name is summed. The residual
    `fused/other` = total_device_ms - sum(tagged), floored at 0 (device time
    not under any tagged leaf region: top-level functional ops, or kernels a
    fusing backend merged away).
    """
    agg: Dict[str, float] = {}
    tagged = 0.0
    for label, ms in records:
        if not label.startswith(OPTYPE_PREFIX):
            continue
        op = label[len(OPTYPE_PREFIX):]
        agg[op] = agg.get(op, 0.0) + ms
        tagged += ms
    residual = total_device_ms - tagged
    agg[FUSED_LABEL] = residual if residual > 0 else 0.0
    return agg
