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


OP_COLUMNS = [
    "model", "config", "op_type",
    "baseline_ms", "config_ms", "delta_ms", "speedup", "fused", "notes",
]


def diff_ops(
    model: str, config: str,
    baseline: Dict[str, float], config_agg: Dict[str, float],
) -> List[dict]:
    """Per-op-type delta rows for one config vs the baseline.

    speedup = baseline_ms / config_ms when both > 0; "folded" when the op
    existed at baseline but is gone under the config (config_ms == 0); ""
    otherwise. fused is True for the `fused/other` row.
    """
    op_types: List[str] = list(baseline.keys())
    for op in config_agg:
        if op not in baseline:
            op_types.append(op)

    rows: List[dict] = []
    for op in op_types:
        b = baseline.get(op, 0.0)
        c = config_agg.get(op, 0.0)
        if b > 0 and c > 0:
            speedup: object = round(b / c, 3)
        elif b > 0 and c == 0:
            speedup = "folded"
        else:
            speedup = ""
        rows.append({
            "model": model,
            "config": config,
            "op_type": op,
            "baseline_ms": round(b, 4),
            "config_ms": round(c, 4),
            "delta_ms": round(b - c, 4),
            "speedup": speedup,
            "fused": op == FUSED_LABEL,
            "notes": "",
        })
    return rows


def write_op_csv(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OP_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OP_COLUMNS})


def rank_leaderboard(rows: List[dict]) -> str:
    """Markdown: per config, op-types ranked by speedup (numeric first, desc).

    The combine-with-friends synthesis - names the biggest per-op win of each
    technique and the ops it removed outright.
    """
    configs: List[str] = []
    for r in rows:
        if r["config"] not in configs:
            configs.append(r["config"])

    out: List[str] = [
        "# DETR Acceleration - Per-Op Speedup Leaderboard",
        "",
        "Per-op-type device-time deltas (torch.profiler self_device_time, "
        "baseline vs config). speedup = baseline_ms / config_ms; `folded` = op "
        "removed by the technique; `fused/other` = device time the profiler could "
        "not attribute to a tagged op-type (top-level functional ops, or kernels a "
        "fusing backend merged away).",
        "",
    ]

    def _key(r: dict) -> float:
        s = r["speedup"]
        return s if isinstance(s, (int, float)) else -1.0

    for config in configs:
        out.append(f"## {config}")
        crows = sorted(
            (r for r in rows if r["config"] == config), key=_key, reverse=True
        )
        for r in crows:
            s = r["speedup"]
            sp_txt = f"{s:.3f}x" if isinstance(s, (int, float)) else (s or "n/a")
            out.append(
                f"- {r['model']} / {r['op_type']}: {sp_txt} "
                f"(saved {r['delta_ms']:.2f} ms)"
            )
        out.append("")

    return "\n".join(out)
